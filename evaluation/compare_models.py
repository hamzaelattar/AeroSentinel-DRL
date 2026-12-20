"""Replay checkpoints on matched seeds and optionally hide only the added motion channels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from environment.observations import OBSERVATION_SIZE
from evaluation.evaluate import checkpoint_environment, episode_predictor, load_policy


def run_episode(env, model, seed, mask_motion=False):
    obs, _ = env.reset(seed=seed)
    predict = episode_predictor(model)
    motion_steps = 0
    while True:
        if env.motion is not None:
            motion_steps += int(np.any(obs[OBSERVATION_SIZE:]))
            if mask_motion:
                obs = obs.copy()
                obs[OBSERVATION_SIZE:] = 0
        obs, _, terminated, truncated, info = env.step(predict(obs))
        if terminated or truncated:
            break
    return dict(seed=seed, success=info["is_success"], coverage=info["coverage"],
                steps=info["episode_steps"], reason=info["end_reason"],
                collision=info["collision_type"], recharges=info["recharges"],
                interventions=info["safety_interventions"], motion_steps=motion_steps)


def compare(checkpoints, stage, seed, episodes, output, mask_motion=False,
            scenario_run=None, avoidance=None):
    if episodes < 1:
        raise ValueError("Choose a positive number of episodes.")
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    reference = None
    for index, path in enumerate(checkpoints):
        model, algorithm = load_policy(path)
        env, name = checkpoint_environment(path, model.num_timesteps, stage_number=stage,
                                           scenario_run=scenario_run)
        try:
            if avoidance is not None:
                env.avoidance.set_mode(avoidance)
            if reference is None:
                reference = (env.stage, env.obstacle_settings, env.regular_street_width_m)
            if reference != (env.stage, env.obstacle_settings, env.regular_street_width_m):
                raise ValueError("The requested checkpoints use different tasks at this stage.")
            for masked in ([False, True] if mask_motion and env.motion else [False]):
                variant = "motion_hidden" if masked else "normal"
                rows = []
                filename = f"{index:02d}_{variant}.csv"
                with (output / filename).open("w", newline="", encoding="utf-8") as file:
                    for i in range(episodes):
                        row = run_episode(env, model, seed + i, masked)
                        if not rows:
                            writer = csv.DictWriter(file, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        file.flush()
                        rows.append(row)
                        print(f"{path.stem} {variant} {i+1}/{episodes} seed={seed+i} {row['reason']}", flush=True)
                record = dict(checkpoint=str(path.resolve()), algorithm=algorithm, stage=name,
                              variant=variant, episodes=episodes, first_seed=seed, file=filename,
                              scenario_run=str(scenario_run) if scenario_run else None,
                              end_reasons=dict(Counter(r["reason"] for r in rows)),
                              total_recharges=sum(r["recharges"] for r in rows),
                              successes=sum(r["success"] for r in rows),
                              mean_coverage=float(np.mean([r["coverage"] for r in rows])),
                              collision_types=dict(Counter(r["collision"] for r in rows if r["collision"])),
                              avoidance=env.avoidance.mode,
                              mean_interventions=float(np.mean([r["interventions"] for r in rows])))
                summary.append(record)
                (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"{name}: {record['successes']}/{episodes} successful", flush=True)
        finally:
            env.close()
    return summary


def main():
    # Avoid loading TensorFlow alongside PyTorch in a CPU replay process.
    import tensorboard.compat
    tensorboard.compat.notf = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--seed", type=int, default=700000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--mask-motion", action="store_true", help="Also replay with the motion input set to zero.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario-run", type=Path, help="Use one saved curriculum and city for all models.")
    parser.add_argument("--avoidance", choices=["active", "monitor"], help="Override braking for this replay only.")
    args = parser.parse_args()
    compare(args.checkpoints, args.stage, args.seed, args.episodes, args.output, args.mask_motion,
            args.scenario_run, args.avoidance)


if __name__ == "__main__":
    main()
