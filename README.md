# Echo Planning for Autonomous Driving
### From Current Observations to Future Trajectories and Back

**Jintao Sun · Hu Zhang · Gangyi Ding · Zhedong Zheng**

[IEEE Transactions on Multimedia, vol. 28, pp. 11867–11876, 2026](https://doi.org/10.1109/TMM.2026.3713776)

[![arXiv](https://img.shields.io/badge/arXiv-2505.18945-b31b1b.svg)](https://arxiv.org/abs/2505.18945)
[![License](https://img.shields.io/badge/SSR%20code-Apache%202.0-blue.svg)](LICENSE)

[Paper](https://arxiv.org/pdf/2505.18945) · [Training](#train-and-evaluate-on-nuscenes) · [Results](#results-reported-in-the-paper) · [Citation](#citation)

**EchoP** trains a camera-based planner to check its own predictions. The planner predicts a trajectory and a future bird’s-eye-view (BEV) representation. A second pass uses the predicted scene and a reversed navigation command to reconstruct the current BEV. This **Current → Future → Current** cycle supplies a training signal without adding a second planning pass at inference.

<p align="center">
  <img src="framework_image.png" width="100%" alt="EchoP forward planning and training-only Echo pass for current BEV reconstruction">
</p>

## Getting started

| Task | Guide |
| --- | --- |
| Install the CUDA and OpenMMLab dependencies | [Environment setup](docs/install.md) |
| Convert nuScenes trainval and CAN bus data | [Data preparation](docs/prepare_dataset.md) |
| Inspect the training cycle and evaluation metrics | [Implementation notes](docs/method.md) |
| Validate routes and launch a CARLA agent | [Bench2Drive](docs/bench2drive.md) |

## Train and evaluate on nuScenes

Run these commands from the repository root after preparing the data. Use the [nuScenes configuration](projects/configs/echop.py) for both training and evaluation.

**Train on four GPUs** with one sample per GPU for 12 epochs.

```bash
python -m torch.distributed.run --nproc_per_node=4 --master_port=2333 \
  tools/train.py projects/configs/echop.py --launcher pytorch --deterministic
```

**Evaluate on one GPU** with the EMA checkpoint produced by training.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py projects/configs/echop.py \
  work_dirs/echop/epoch_12_ema.pth --launcher none --eval bbox
```

The evaluator prints displacement and collision metrics for valid future trajectories at 1, 2 and 3 seconds. The [metric guide](docs/method.md#reading-the-evaluator) explains the two aggregation conventions and timing options.

## Results reported in the paper

### nuScenes · [Table II](https://arxiv.org/pdf/2505.18945#page=6)

| Protocol | L2 1s | 2s | 3s | Avg. (m) ↓ | Collision 1s | 2s | 3s | Avg. (%) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UniAD | 0.23 | 0.60 | 1.27 | **0.70** | 0.02 | 0.12 | 0.39 | **0.17** |
| VAD | 0.17 | 0.33 | 0.58 | **0.36** | 0.03 | 0.05 | 0.14 | **0.07** |

### Bench2Drive · [Table III](https://arxiv.org/pdf/2505.18945#page=7)

| Avg. L2 (m) ↓ | Driving score ↑ | Success rate (%) ↑ | Efficiency ↑ |
| ---: | ---: | ---: | ---: |
| 0.79 | 50.35 | 26.54 | 185.18 |

## Citation

```bibtex
@article{sun2026echo,
  title={Echo Planning for Autonomous Driving: From Current Observations to Future Trajectories and Back},
  author={Sun, Jintao and Zhang, Hu and Ding, Gangyi and Zheng, Zhedong},
  journal={IEEE Transactions on Multimedia},
  volume={28},
  pages={11867--11876},
  year={2026},
  doi={10.1109/TMM.2026.3713776}
}
```

## Acknowledgements

We thank the authors of [SSR](https://github.com/PeidongLi/SSR), [VAD](https://github.com/hustvl/VAD), [BEVFormer](https://github.com/fundamentalvision/BEVFormer), [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) and [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive). See [NOTICE](NOTICE) for code origins and the [SSR license](LICENSE).
