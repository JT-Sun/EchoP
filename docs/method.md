# EchoP implementation notes

## Current → Future → Current

The [paper](https://arxiv.org/pdf/2505.18945#page=4) describes a forward planner and a training-only Echo pass. The registry keys `SSR`, `SSRHead` and `SSRPerceptionTransformer` preserve compatibility with the SSR plugin and parameter names.

| Stage | Implementation | What to inspect |
| --- | --- | --- |
| Temporal inputs | [prepare_train_data](../projects/mmdet3d_plugin/datasets/nuscenes_vad_dataset.py) | History, current sample and future supervision are packed into a queue. The final two slots hold current and future inputs. |
| Scene encoding | [SSRHead.forward](../projects/mmdet3d_plugin/SSR/SSR_head.py) | A navigation embedding conditions a 100 × 100 BEV. The token learner produces 16 scene queries with 256 feature channels and separate positions. |
| Planning | [SSRHead.loss](../projects/mmdet3d_plugin/SSR/SSR_head.py) | Three branches predict six displacements each. Command and validity masks select the L1 targets. |
| Forward model | [forward_pts_train](../projects/mmdet3d_plugin/SSR/SSR_recur.py) | Motion-conditioned queries pass through the latent world model and [TokenFuser](../projects/mmdet3d_plugin/SSR/tokenlearner.py). The future BEV target is detached. |
| Echo pass | [_predict_second_bev](../projects/mmdet3d_plugin/SSR/SSR_recur.py) | The predicted future BEV enters the shared scene and waypoint decoders with a reversed command. The reconstructed current BEV is compared to a detached current target. Gradients flow through the predicted future BEV. |
| Inference | [simple_test_pts](../projects/mmdet3d_plugin/SSR/SSR_recur.py) | Select the command branch and accumulate displacements. The reverse reconstruction runs only during training. |

## Training recipe

The [configuration](../projects/configs/echop.py) follows the archived four-GPU EMA run. It uses ResNet-50, 0.4 image scaling (640 × 360 before padding), AdamW at 5 × 10⁻⁵, 500 warm-up iterations and a cosine schedule. Batch size must remain one per GPU because the head reads the first sample's command.

| Objective | Logged key | Weight |
| --- | --- | ---: |
| Masked trajectory L1 | `loss_plan_reg` | 1.2 |
| Future BEV MSE | `loss_bev` | 0.5 |
| Current BEV MSE | `loss_bev_rev` | 0.1 |

The [EMA hook](../projects/mmdet3d_plugin/SSR/hooks/ema.py) starts in epoch 1 with decay 0.996 and an initial update count of 10,560. Each epoch saves a standard checkpoint and a separate EMA checkpoint. The original training schedule uses a 24-epoch validation interval, so run the [standalone evaluation](../README.md#train-and-evaluate-on-nuscenes) after epoch 12.

### Two details that affect comparisons

1. **Command reversal.** The [converter](../tools/data_converter/vad_nuscenes_converter.py) orders commands as right, left, straight. The [paper mode](../projects/mmdet3d_plugin/SSR/commands.py) flattens the singleton axes and permutes channels to `[1, 0, 2]`. The [archive mode](../projects/configs/echop_archive.py) retains the original last-axis flip and extra dimension. With a formatted command of shape `[1, 1, 1, 3]`, the archived nonzero lookup reads a singleton coordinate and selects branch 0 for all three commands. This difference affects the training signal. The reported scores have not been attributed to either mode by a new evaluation.
2. **Future target.** The paper denotes the future state by t+1. The archived loader uses an offset of three dataset entries. Both configurations retain `data.train.future_offset=3`, clamp the index at the dataset end and reuse the current sample when the candidate crosses a scene boundary. To study adjacent frames separately, pass `--cfg-options data.train.future_offset=1` and choose a separate work directory.

## Reading the evaluator

Only samples with a valid future contribute to the [dataset averages](../projects/mmdet3d_plugin/datasets/nuscenes_vad_dataset.py). At each horizon, the [metric implementation](../projects/mmdet3d_plugin/SSR/planner/metric_stp3.py) exposes two conventions.

| Printed keys at 1 second | Aggregation |
| --- | --- |
| `plan_L2_stp3_1s`, `plan_obj_box_col_stp3_1s` | Value at the final step of the horizon |
| `plan_L2_1s`, `plan_obj_box_col_1s` | Mean over all steps through the horizon |

Use the analogous keys at 2 and 3 seconds. Multiply box collision fractions by 100 for percentages, then average the three horizons for the table summary. Center-point collision values use separate `plan_obj_col` keys.

### Timing

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py projects/configs/echop.py \
  work_dirs/echop/epoch_12_ema.pth --launcher none \
  --speed-test --speed-scope e2e --warmup 100 --iters 500
```

The `e2e` scope iterates over the data loader. The `model` scope reuses one batch. Both invoke the test forward path, including metric computation. Record the scope, hardware, input shape and batch size with any timing result.
