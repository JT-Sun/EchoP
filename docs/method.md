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

## Training configuration

Use [echop.py](../projects/configs/echop.py) for new runs. The Echo pass swaps left and right and keeps straight unchanged. The configuration defines temporal sampling, loss weights, the learning rate schedule and EMA settings. Use one sample per GPU and run [evaluation](../README.md#train-and-evaluate-on-nuscenes) separately after training.

[echop_archive.py](../projects/configs/echop_archive.py) preserves the earlier command indexing and temporal sampling for comparison. These settings affect training only.

## Reading the evaluator

The [nuScenes converter](../tools/data_converter/vad_nuscenes_converter.py) follows SSR and derives the navigation command from the final annotated lateral displacement. Values at or above 2 m indicate right, values at or below −2 m indicate left, and all others indicate straight. Open-loop evaluation supplies this command to the planner.

Only samples with a valid future contribute to the [dataset averages](../projects/mmdet3d_plugin/datasets/nuscenes_vad_dataset.py). At each horizon, the [metric implementation](../projects/mmdet3d_plugin/SSR/planner/metric_stp3.py) exposes two conventions.

| Printed keys at 1 second | Aggregation |
| --- | --- |
| `plan_L2_stp3_1s`, `plan_obj_box_col_stp3_1s` | Value at the final step of the horizon |
| `plan_L2_1s`, `plan_obj_box_col_1s` | Mean over all steps through the horizon |

Use the analogous keys at 2 and 3 seconds. Multiply box collision fractions by 100 for percentages, then average the three horizons for the table summary. The SSR collision metric masks steps where the ground-truth box overlaps occupancy. Center-point collision values use separate `plan_obj_col` keys.

### Timing

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py projects/configs/echop.py \
  work_dirs/echop/epoch_12_ema.pth --launcher none \
  --speed-test --speed-scope e2e --warmup 100 --iters 500
```

The `e2e` scope iterates over the data loader. The `model` scope reuses one batch. Both invoke the test forward path, including metric computation. Record the scope, hardware, input shape and batch size with any timing result.
