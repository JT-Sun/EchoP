# Closed-loop evaluation with Bench2Drive

Use the [launcher](../tools/bench2drive/evaluate.py) with a Bench2Drive-compatible agent, its model configuration and a matching checkpoint. The launcher forwards the agent's `config+checkpoint` argument and sets the trajectory planner mode. Keep the simulator environment separate from the nuScenes environment.

## Prepare the simulator

Follow the [Bench2Drive setup guide](https://github.com/Thinklab-SJTU/Bench2Drive/tree/55831bf43c8097404157753afb21990a192c7a6d) for CARLA 0.9.15, additional maps, the Python API and ScenarioRunner. Use an isolated simulator machine with a dedicated GPU. The upstream evaluator manages simulator processes on the assigned GPU.

```bash
git clone https://github.com/Thinklab-SJTU/Bench2Drive.git ../Bench2Drive
git -C ../Bench2Drive checkout 55831bf43c8097404157753afb21990a192c7a6d
```

## Check the split

These commands only parse the route XML. They require Python and no simulator.

```bash
python tools/bench2drive/evaluate.py --benchmark ../Bench2Drive --split dev10 --check-routes
python tools/bench2drive/evaluate.py --benchmark ../Bench2Drive --split bench220 --check-routes
```

| Split | Expected unique routes | Purpose |
| --- | ---: | --- |
| `dev10` | 10 | Check agent integration and logging |
| `bench220` | 220 | Full benchmark for comparison with Table III |

## Run the evaluator

Set the following environment variables to the paths for your deployment. `B2D_ZOO` points to the model code root. `B2D_AGENT` points to the Python agent entry point. `B2D_CONFIG` and `B2D_CHECKPOINT` must match that agent's sensor layout, navigation encoding and controller.

```bash
python tools/bench2drive/evaluate.py \
  --benchmark ../Bench2Drive --carla "${CARLA_ROOT:?}" --zoo "${B2D_ZOO:?}" \
  --agent "${B2D_AGENT:?}" --config "${B2D_CONFIG:?}" --checkpoint "${B2D_CHECKPOINT:?}" \
  --split dev10 --output work_dirs/b2d_dev10 --gpu 0
```

Run with `--split bench220 --output work_dirs/b2d_220` for all 220 routes. Each invocation expects a fresh output directory. The evaluator writes `routes.json` and the agent receives a `frames` output path. Verify that all expected route IDs have completed once before aggregating results.

For a complete 220-route run, use the upstream [score aggregation](https://github.com/Thinklab-SJTU/Bench2Drive/blob/55831bf43c8097404157753afb21990a192c7a6d/tools/merge_route_json.py) and [efficiency evaluation](https://github.com/Thinklab-SJTU/Bench2Drive/blob/55831bf43c8097404157753afb21990a192c7a6d/tools/efficiency_smoothness_benchmark.py). The latter needs per-route `metric_info.json` files from the agent. The merge script divides by 220 even for partial runs, so keep Dev10 outputs separate.

```bash
python ../Bench2Drive/tools/merge_route_json.py -f work_dirs/b2d_220
python ../Bench2Drive/tools/efficiency_smoothness_benchmark.py \
  -f work_dirs/b2d_220/merged.json -m work_dirs/b2d_220/frames
```
