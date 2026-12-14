# Adapted for EchoP from SSR. See NOTICE.

import sys
sys.path.append('')
import argparse
import mmcv
import os
import torch
import torch.distributed as dist
torch.multiprocessing.set_sharing_strategy('file_system')
import warnings
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
from projects.mmdet3d_plugin.SSR.apis.test import custom_multi_gpu_test
from mmdet.datasets import replace_ImageToTensor
import time
import os.path as osp

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--json_dir', help='json parent dir name file')  # NOTE: json file parent folder name
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
             'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
             'useful when you want to format the result to a specific format and '
             'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
             ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
             'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
             'in xxx=yyy format will be merged into config file. If the value to '
             'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
             'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
             'Note that the quotation marks are necessary and that no white space '
             'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
             'format will be kwargs for dataset.evaluate() function (deprecate), '
             'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
             'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)

    # ---------------- FPS options ----------------
    parser.add_argument('--speed-test', action='store_true',
                        help='only benchmark FPS (no eval/format/show/save)')
    parser.add_argument('--warmup', type=int, default=100,
                        help='warmup iterations for FPS measurement')
    parser.add_argument('--iters', type=int, default=500,
                        help='measured iterations for FPS measurement')
    parser.add_argument('--speed-scope', type=str, default='model',
                        choices=['model', 'model+scatter', 'e2e'],
                        help='FPS scope: model / model+scatter / e2e')
    # --------------------------------------------

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _dist_available():
    return dist.is_available() and dist.is_initialized()


@torch.no_grad()
def benchmark_fps(model, data_loader, warmup=100, iters=500, scope='model', samples_per_iter=1):
    """
    输出口径：
      - fps_total: 分布式汇总吞吐（world_size合并）
      - fps_per_gpu: 单卡等效吞吐（以 max-rank 时间为基准）
      - latency_ms: ms/iter（max-rank）
      - e2e: 额外输出 data_ms / infer_ms
    """
    model.eval()
    rank, world_size = get_dist_info()

    one_batch = None
    if scope in ['model', 'model+scatter']:
        one_batch = next(iter(data_loader))

    # warmup
    if scope in ['model', 'model+scatter']:
        for _ in range(warmup):
            _ = model(return_loss=False, rescale=True, **one_batch)
        _cuda_sync()
    else:
        it = iter(data_loader)
        for _ in range(warmup):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(data_loader)
                batch = next(it)
            _ = model(return_loss=False, rescale=True, **batch)
        _cuda_sync()

    if _dist_available():
        dist.barrier()

    if scope in ['model', 'model+scatter']:
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(return_loss=False, rescale=True, **one_batch)
        _cuda_sync()
        t_local = time.perf_counter() - t0

        if _dist_available():
            t_tensor = torch.tensor([t_local], device='cuda' if torch.cuda.is_available() else 'cpu')
            dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
            t_max = float(t_tensor.item())
        else:
            t_max = float(t_local)

        total_samples = iters * samples_per_iter * world_size
        fps_total = total_samples / max(t_max, 1e-12)
        fps_per_gpu = (iters * samples_per_iter) / max(t_max, 1e-12)
        latency_ms = (t_max / iters) * 1000.0

        return dict(
            scope=scope,
            warmup=warmup,
            iters=iters,
            world_size=world_size,
            samples_per_iter=samples_per_iter,
            fps_total=fps_total,
            fps_per_gpu=fps_per_gpu,
            latency_ms=latency_ms
        )

    elif scope == 'e2e':
        it = iter(data_loader)
        data_time = 0.0
        infer_time = 0.0

        for _ in range(iters):
            t_data0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(data_loader)
                batch = next(it)
            t_data1 = time.perf_counter()

            _cuda_sync()
            t_inf0 = time.perf_counter()
            _ = model(return_loss=False, rescale=True, **batch)
            _cuda_sync()
            t_inf1 = time.perf_counter()

            data_time += (t_data1 - t_data0)
            infer_time += (t_inf1 - t_inf0)

        t_local = data_time + infer_time

        if _dist_available():
            t_tensor = torch.tensor([t_local], device='cuda' if torch.cuda.is_available() else 'cpu')
            dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
            t_max = float(t_tensor.item())
        else:
            t_max = float(t_local)

        total_samples = iters * samples_per_iter * world_size
        fps_total = total_samples / max(t_max, 1e-12)
        fps_per_gpu = (iters * samples_per_iter) / max(t_max, 1e-12)

        latency_ms = (t_max / iters) * 1000.0
        data_ms = (data_time / iters) * 1000.0
        infer_ms = (infer_time / iters) * 1000.0

        return dict(
            scope=scope,
            warmup=warmup,
            iters=iters,
            world_size=world_size,
            samples_per_iter=samples_per_iter,
            fps_total=fps_total,
            fps_per_gpu=fps_per_gpu,
            latency_ms=latency_ms,
            data_ms=data_ms,
            infer_ms=infer_ms,
        )

    else:
        raise ValueError(f'Unknown scope: {scope}')


def _peek_img_shape(data_loader, cfg):
    """
    用于判断每个 iter 实际喂给模型的 img 维度：
      - 常见情况1: [N_cam, C, H, W]
      - 常见情况2: [T, N_cam, C, H, W]
    同时打印 cfg 中 queue_length / video_test_mode 便于解释口径。
    """
    try:
        batch = next(iter(data_loader))
        img = batch.get('img', None)
        if img is None:
            return {}

        # mmcv DataContainer
        if hasattr(img, 'data'):
            img = img.data

        # batch size=1 时经常是 list/tuple
        if isinstance(img, (list, tuple)) and len(img) > 0:
            x = img[0]
        else:
            x = img

        if torch.is_tensor(x):
            shape = tuple(x.shape)
            T = None
            Nc = None
            if x.dim() == 5:
                # [T, N_cam, C, H, W]
                T, Nc = x.shape[0], x.shape[1]
            elif x.dim() == 4:
                # [N_cam, C, H, W] 或 [T*N_cam, C, H, W]
                Nc = x.shape[0]
            return dict(
                img_shape=shape,
                T=T,
                N_cam=Nc,
                cfg_queue_length=int(cfg.get('queue_length', 1)) if isinstance(cfg, dict) else int(getattr(cfg, 'queue_length', 1) or 1),
                video_test_mode=bool(cfg.model.get('video_test_mode', False)) if hasattr(cfg, 'model') else None
            )
        else:
            return dict(img_type=str(type(x)))
    except Exception as e:
        return dict(err=str(e))


def main():
    args = parse_args()

    # speed-test 可以不指定 out/eval/show
    assert args.speed_test or args.out or args.eval or args.format_only or args.show or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir", or use "--speed-test".')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plugin, registry will be updated
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                importlib.import_module(_module_path)
            else:
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                importlib.import_module(_module_path)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None

    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max([ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)

    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    # old versions did not save class info in checkpoints, this workaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES

    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        model.PALETTE = dataset.PALETTE

    # -------------------- SPEED TEST --------------------
    if args.speed_test:
        rank, world_size = get_dist_info()

        if not distributed:
            if torch.cuda.is_available():
                model = model.cuda()
            model = MMDataParallel(model, device_ids=[0])
        else:
            if torch.cuda.is_available():
                model = model.cuda()
            model = MMDistributedDataParallel(
                model,
                device_ids=[torch.cuda.current_device()] if torch.cuda.is_available() else None,
                broadcast_buffers=False
            )

        stats = benchmark_fps(
            model=model,
            data_loader=data_loader,
            warmup=args.warmup,
            iters=args.iters,
            scope=args.speed_scope,
            samples_per_iter=samples_per_gpu,
        )

        if rank == 0:
            peek = _peek_img_shape(data_loader, cfg)
            print("\n================= SPEED TEST =================")
            print(f"[SPEED] scope           : {stats['scope']}")
            print(f"[SPEED] warmup / iters   : {stats['warmup']} / {stats['iters']}")
            print(f"[SPEED] world_size       : {stats['world_size']}")
            print(f"[SPEED] samples/iter/gpu  : {stats['samples_per_iter']}")
            if 'cfg_queue_length' in peek:
                print(f"[SPEED] cfg.queue_length : {peek.get('cfg_queue_length')}")
            if 'video_test_mode' in peek:
                print(f"[SPEED] video_test_mode  : {peek.get('video_test_mode')}")
            if 'img_shape' in peek:
                print(f"[SPEED] batch.img shape  : {peek.get('img_shape')} (N_cam={peek.get('N_cam')}, T={peek.get('T')})")
            elif 'img_type' in peek:
                print(f"[SPEED] batch.img type   : {peek.get('img_type')}")
            elif 'err' in peek:
                print(f"[SPEED] peek err         : {peek.get('err')}")

            print(f"[SPEED] latency (max-rank): {stats['latency_ms']:.3f} ms/iter")
            print(f"[SPEED] FPS(total)       : {stats['fps_total']:.2f}")
            print(f"[SPEED] FPS(per_gpu_eq)  : {stats['fps_per_gpu']:.2f}")

            # 如果能从 img shape 推断出每 iter 真正吃了 T 帧，则给一个“raw-frame 等效 FPS”
            T_in = peek.get('T', None) if isinstance(peek, dict) else None
            if isinstance(T_in, int) and T_in > 1:
                fps_raw = stats['fps_per_gpu'] * T_in
                print(f"[SPEED] equiv raw-frame FPS (x{T_in}) : {fps_raw:.2f}")

            if stats['scope'] == 'e2e':
                print(f"[SPEED]   data_time      : {stats['data_ms']:.3f} ms/iter")
                print(f"[SPEED]   infer_time      : {stats['infer_ms']:.3f} ms/iter")
            print("================================================\n")
        return
    # ----------------------------------------------------

    # normal test/eval path
    if not distributed:
        if torch.cuda.is_available():
            model = model.cuda()
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda() if torch.cuda.is_available() else model,
            device_ids=[torch.cuda.current_device()] if torch.cuda.is_available() else None,
            broadcast_buffers=False
        )
        outputs = custom_multi_gpu_test(model, data_loader, args.tmpdir, args.gpu_collect)

    if isinstance(outputs, list):
        outputs = dict(bbox_results=outputs)
    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            if isinstance(outputs, list):
                mmcv.dump(outputs, args.out)
            else:
                mmcv.dump(outputs['bbox_results'], args.out)

        kwargs = {} if args.eval_options is None else args.eval_options
        kwargs['jsonfile_prefix'] = osp.join(
            'test',
            args.config.split('/')[-1].split('.')[-2],
            time.ctime().replace(' ', '_').replace(':', '_')
        )

        if args.format_only:
            dataset.format_results(outputs['bbox_results'], **kwargs)

        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in ['interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule']:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            print(dataset.evaluate(outputs['bbox_results'], **eval_kwargs))


if __name__ == '__main__':
    main()
