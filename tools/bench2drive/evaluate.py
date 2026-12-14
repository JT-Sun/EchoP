"""Validate a Bench2Drive split and launch the external CARLA evaluator."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

SPLITS = {
    "dev10": ("drivetransformer_bench2drive_dev10.xml", 10),
    "bench220": ("bench2drive220.xml", 220),
}


def validate_routes(xml, expected):
    routes = ET.parse(xml).findall("route")
    ids = [route.get("id") for route in routes]
    if len(ids) != expected or len(set(ids)) != expected or not all(ids):
        raise ValueError(f"{xml} contains {len(ids)} routes. Expected {expected} unique route IDs.")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--check-routes", action="store_true")
    for flag in ("agent", "config", "checkpoint", "output", "zoo", "carla"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tm-port", type=int, default=50000)
    args = parser.parse_args()
    root = args.benchmark.resolve()
    filename, count = SPLITS[args.split]
    routes = root / "leaderboard/data" / filename
    try:
        ids = validate_routes(routes, count)
    except (OSError, ValueError, ET.ParseError) as error:
        parser.error(str(error))
    print(f"{args.split} — {len(ids)} unique routes", flush=True)
    if args.check_routes:
        return
    for flag in ("agent", "config", "checkpoint", "output", "zoo", "carla"):
        value = getattr(args, flag)
        if value is None:
            parser.error(f"--{flag} is required for simulation")
        setattr(args, flag, value.resolve())
    evaluator = root / "leaderboard/leaderboard/leaderboard_evaluator.py"
    for path in (evaluator, args.agent, args.config, args.checkpoint, args.carla / "CarlaUE4.sh"):
        if not path.is_file():
            parser.error(f"Missing file {path}")
    for path in (root / "scenario_runner", args.zoo):
        if not path.is_dir():
            parser.error(f"Missing directory {path}")
    if "+" in str(args.config) or "+" in str(args.checkpoint):
        parser.error("The agent uses + as a delimiter. Choose paths without +.")
    if args.output.exists():
        parser.error("Choose a new output directory to avoid mixing route results.")
    args.output.mkdir(parents=True)
    paths = [args.agent.parent, args.zoo, root, root / "leaderboard", root / "scenario_runner",
             args.carla / "PythonAPI", args.carla / "PythonAPI/carla"]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               CARLA_ROOT=str(args.carla), CARLA_SERVER=str(args.carla / "CarlaUE4.sh"),
               LEADERBOARD_ROOT=str(root / "leaderboard"),
               SCENARIO_RUNNER_ROOT=str(root / "scenario_runner"), IS_BENCH2DRIVE="True",
               PLANNER_TYPE="traj", SAVE_PATH=str(args.output / "frames"),
               CUDA_VISIBLE_DEVICES=str(args.gpu), CHALLENGE_TRACK_CODENAME="SENSORS")
    subprocess.run([
        sys.executable, str(evaluator), f"--routes={routes}", "--repetitions=1",
        "--track=SENSORS", f"--checkpoint={args.output / 'routes.json'}",
        f"--agent={args.agent}", f"--agent-config={args.config}+{args.checkpoint}",
        "--debug=0", f"--port={args.port}", f"--traffic-manager-port={args.tm_port}",
        f"--gpu-rank={args.gpu}",
    ], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
