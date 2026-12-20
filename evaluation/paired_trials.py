"""Evaluate waypoint control and 110-input policies on identical, unassisted simulations."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from environment.observations import OBSERVATION_SIZE
from evaluation.compare_models import run_episode
from evaluation.evaluate import checkpoint_environment, load_policy


class WaypointOnly:
    """Zero residual leaves the waypoint controller in charge of the entire flight."""

    def predict(self, observation, **kwargs):
        return np.zeros(4, dtype=np.float32), None


def summarize(rows, baseline):
    outcomes = Counter(row["reason"] for row in rows)
    contacts = Counter(row["collision"] for row in rows if row["collision"])
    successes = sum(bool(row["success"]) for row in rows)
    pairs = None
    if baseline is not None:
        pairs = dict(both_success=0, model_only=0, baseline_only=0, both_failed=0)
        for row in rows:
            if baseline[row["seed"]]:
                key = "both_success" if row["success"] else "baseline_only"
            else:
                key = "model_only" if row["success"] else "both_failed"
            pairs[key] += 1
    return dict(episodes=len(rows), successes=successes, success_rate=successes / len(rows),
                mean_coverage=float(np.mean([row["coverage"] for row in rows])),
                collisions=outcomes["collision"], collision_types=dict(contacts),
                boundary=outcomes["boundary"], stalls=outcomes["stalled"],
                interventions=sum(int(row["interventions"]) for row in rows),
                total_recharges=sum(int(row["recharges"]) for row in rows),
                end_reasons=dict(outcomes), paired_vs_baseline=pairs)


def compare(scenario_run, stage, seed, episodes, output, checkpoints=(), *,
            only_baseline=False, skip_baseline=False):
    if episodes < 1 or seed < 0:
        raise ValueError("Use at least one episode and a nonnegative seed.")
    if only_baseline and (skip_baseline or checkpoints):
        raise ValueError("Baseline-only evaluation takes no checkpoints.")
    if not only_baseline and not checkpoints:
        raise ValueError("Supply a checkpoint or use --only-baseline.")

    scenario = Path(scenario_run).resolve()
    if scenario.name == "config" and not (scenario / "run.yaml").exists():
        scenario = scenario.parent
    if not (scenario / "run.yaml").is_file():
        raise ValueError("Expected the directory of a saved run with run.yaml and config/.")

    # The run.yaml path anchors ALL settings, including drone.yaml and speed limits.
    # Checkpoints supply network weights only. Every episode explicitly resets its seed.
    env, name = checkpoint_environment(scenario / "run.yaml", 0, stage_number=stage)
    output = Path(output)
    records = []
    baseline = None
    try:
        if env.navigation != "residual" or env.observation_space.shape != (OBSERVATION_SIZE,):
            raise ValueError("A paired trial requires residual navigation and 110 observations.")
        env.avoidance.set_mode("monitor")
        arms = [] if skip_baseline else [("baseline", None)]
        arms.extend((f"model_{i:02d}", Path(path).resolve())
                    for i, path in enumerate(checkpoints, start=1))
        output.mkdir(parents=True, exist_ok=True)
        if (output / "summary.json").exists():
            raise FileExistsError("Choose a new output directory for each trial.")
        for label, path in arms:
            model, algorithm = (WaypointOnly(), "waypoints") if path is None else load_policy(path)
            if path is not None and (model.observation_space.shape != env.observation_space.shape
                                     or model.action_space.shape != env.action_space.shape):
                raise ValueError(f"{path} must accept 110 inputs and produce four actions.")
            rows = []
            filename = label + ".csv"
            with (output / filename).open("x", newline="", encoding="utf-8") as stream:
                for i in range(episodes):
                    row = run_episode(env, model, seed + i)
                    if not rows:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    print(f"{label} {i+1}/{episodes} seed={row['seed']} {row['reason']}", flush=True)
            record = dict(arm=label, algorithm=algorithm, checkpoint=str(path) if path else None,
                          scenario_run=str(scenario), stage=name, stage_number=stage,
                          first_seed=seed, avoidance=env.avoidance.mode,
                          max_speed_m_s=float(env.action_limits[0]),
                          reference_speed_m_s=float(env.reference_speed), file=filename,
                          **summarize(rows, baseline))
            if path is None:
                baseline = {r["seed"]: r["success"] for r in rows}
            records.append(record)
            tmp = output / "summary.json.tmp"
            tmp.write_text(json.dumps(records, indent=2), encoding="utf-8")
            tmp.replace(output / "summary.json")
            print(f"{label} completed {record['successes']}/{episodes} missions", flush=True)
            del model
    finally:
        env.close()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--scenario-run", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--episodes", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-baseline", action="store_true")
    group.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    if args.checkpoints:
        # Use the lightweight TensorBoard backend before importing SB3.
        import tensorboard.compat
        tensorboard.compat.notf = True
        import torch
        torch.set_num_threads(1)
    compare(**vars(args))


if __name__ == "__main__":
    main()
