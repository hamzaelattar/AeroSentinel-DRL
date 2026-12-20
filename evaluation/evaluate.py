import argparse
import csv
from itertools import count
import time
from pathlib import Path

import numpy as np
import pybullet as p
import yaml

from environment.curriculum import CurriculumDroneEnv, load_curriculum


def checkpoint_environment(checkpoint, timesteps, render_mode=None, stage_number=None, scenario_run=None):
    """Optionally share a test curriculum and city while preserving each policy's sensors."""
    checkpoint = Path(checkpoint).resolve()
    run_dir = next((parent for parent in checkpoint.parents if (parent / "run.yaml").is_file()), None)
    if run_dir is None:
        raise ValueError("Select a checkpoint from a training run.")
    with open(run_dir / "run.yaml", encoding="utf-8") as file:
        run = yaml.safe_load(file)
    if scenario_run is not None and stage_number is None:
        raise ValueError("A shared test curriculum requires an explicit stage.")
    snapshot = (Path(scenario_run) if scenario_run is not None else run_dir) / "config"
    stages, obstacles, street_width = load_curriculum(snapshot / "curriculum.yaml")
    start_index = run["settings"].get("start_stage", 1) - 1
    boundaries = np.cumsum(run["settings"]["stage_timesteps"][start_index:])
    index = min(start_index + int(np.searchsorted(boundaries, timesteps, side="left")), len(stages) - 1)
    progress_path = run_dir / "curriculum_progress.yaml"
    if progress_path.exists():
        with progress_path.open(encoding="utf-8") as file:
            history = yaml.safe_load(file) or []
        passed = [entry for entry in history if entry["passed"] and entry["timesteps"] < timesteps]
        index = min(start_index + len(passed), len(stages) - 1)
    if stage_number is not None:
        if not 1 <= stage_number <= len(stages):
            raise ValueError(f"Choose a stage between 1 and {len(stages)}.")
        index = stage_number - 1
    env = CurriculumDroneEnv(
        stages[index], obstacles, street_width, render_mode=render_mode, validation=True,
        city_config_path=snapshot / "city.yaml", drone_config_path=run_dir / "config" / "drone.yaml",
        rewards_config_path=snapshot / "rewards.yaml",
    )
    return env, stages[index].name


def _plot_trace(env, rows, path, label):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    city = env.city
    extent = (0, city["size"], 0, city["size"])
    times = [row["time_s"] for row in rows]
    positions = np.array([(row["x_m"], row["y_m"]) for row in rows])
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.3))
    road = fig.add_subplot(grid[:, 0])
    velocity = fig.add_subplot(grid[0, 1])
    yaw = fig.add_subplot(grid[1, 1], sharex=velocity)
    fig.suptitle(label)

    road.imshow(city["road_mask"], extent=extent, origin="lower",
                cmap=ListedColormap(["#faf8f3", "#e0e5e8"]), interpolation="nearest")
    road.imshow(np.ma.masked_equal(city["height_map"], 0), extent=extent, origin="lower",
                cmap="Greys", interpolation="nearest", alpha=0.65)
    route = np.array(env.mission.patrol_route)
    road.plot(route[:, 0], route[:, 1], "--", color="#687780", label="Patrouille prévue")
    road.plot(positions[:, 0], positions[:, 1], color="#176aa5", linewidth=2, label="Trajectoire observée")
    road.scatter(*positions[0], color="#20855e", label="Départ")
    road.scatter(*positions[-1], color="#cc5024", label="Dernière position")
    road.set(xlabel="X (m)", ylabel="Y (m)", title="Trajectoire dans la ville", aspect="equal")
    road.legend(loc="best", fontsize=8)

    for key, color in (("vx_m_s", "#176aa5"), ("vy_m_s", "#b44917"), ("vz_m_s", "#298660")):
        velocity.plot(times, [row[key] for row in rows], color=color, label=key.split("_")[0])
    velocity.set(title="Commandes de vitesse", ylabel="m/s")
    velocity.legend(loc="best", ncol=3)
    velocity.grid(alpha=0.25)
    yaw.plot(times, [row["yaw_rate_rad_s"] for row in rows], color="#70519e")
    yaw.set(title="Commande de lacet", xlabel="Temps simulé (s)", ylabel="rad/s")
    yaw.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def preview(env, predict, output_dir, label, seed=42, max_steps=300, show=False, hold=False,
            follow_camera=True):
    """Record policy actions during a bounded or terminal-only rollout."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unbounded = max_steps is None
    if unbounded:
        env.max_episode_steps = float("inf")
    elif max_steps <= 0:
        raise ValueError("Preview steps must be positive.")

    observation, _ = env.reset(seed=seed)
    client = env.simulation.client_id
    previous = env.mission.position
    trajectory = []
    text_id = -1
    target_id = -1
    reason = "window_closed" if unbounded else "preview_limit"
    period = env.physics_steps_per_action * env.physics_timestep
    steps = count() if unbounded else range(max_steps)
    recorded = 0
    coverage = 0.0

    print("Live simulation: no time limit." if unbounded else f"Preview: at most {max_steps} actions.", flush=True)
    try:
        with (output_dir / "actions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = None
            for step in steps:
                if show and not p.isConnected(physicsClientId=client):
                    reason = "window_closed"
                    break

                action = np.asarray(predict(observation), dtype=float)
                observation, reward, terminated, truncated, info = env.step(action)
                command = env.last_command
                position = env.mission.position
                target = env.mission.target
                row = {
                    "step": step + 1, "time_s": info["elapsed_seconds"],
                    "action_vx": action[0], "action_vy": action[1], "action_vz": action[2], "action_yaw": action[3],
                    "vx_m_s": command[0], "vy_m_s": command[1], "vz_m_s": command[2],
                    "yaw_rate_rad_s": command[3], "x_m": position[0], "y_m": position[1], "z_m": position[2],
                    "reward": reward, "coverage": info["coverage"], "state": info["mission_state"],
                    "collision_type": info["collision_type"], "safety_risk": info["safety_risk"],
                    "risky_commands": info["risky_commands"],
                    "safety_interventions": info["safety_interventions"], "minimum_ttc_s": info["minimum_ttc_s"],
                }
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                recorded += 1
                coverage = info["coverage"]
                if recorded % 10 == 0:
                    file.flush()
                if not unbounded:
                    trajectory.append(row)

                if show:
                    # Limit the number of persistent trail lines in an unlimited session.
                    p.addUserDebugLine(
                        previous, position, (0.15, 0.65, 1), lineWidth=2,
                        lifeTime=30 if unbounded else 0, physicsClientId=client,
                    )
                    keys = p.getKeyboardEvents(physicsClientId=client)
                    if any(keys.get(key, 0) & p.KEY_WAS_TRIGGERED for key in (ord("f"), ord("F"))):
                        follow_camera = not follow_camera
                        print(f"Camera follow: {follow_camera}", flush=True)
                    if follow_camera:
                        p.resetDebugVisualizerCamera(32, 35, -55, position, physicsClientId=client)
                    if target is not None:
                        target_id = p.addUserDebugLine(
                            position, target, (0.15, 0.85, 0.25), lineWidth=2,
                            replaceItemUniqueId=target_id, physicsClientId=client,
                        )
                    text = f"vx {command[0]:+.2f}  vy {command[1]:+.2f}  vz {command[2]:+.2f}  yaw {command[3]:+.2f}"
                    if terminated:
                        text = f"Mission ended: {info['end_reason']}"
                    text_id = p.addUserDebugText(
                        text, (position[0], position[1], position[2] + 3),
                        textColorRGB=(1, 1, 0.25), textSize=1.25,
                        replaceItemUniqueId=text_id, physicsClientId=client,
                    )
                    time.sleep(period)
                previous = position
                if terminated or truncated:
                    reason = info["end_reason"]
                    break
    except KeyboardInterrupt:
        reason = "interrupted"
        raise
    finally:
        if trajectory:
            _plot_trace(env, trajectory, output_dir / "actions.png", label)
        if recorded:
            print(f"Steps: {recorded} | End: {reason} | Coverage: {coverage:.1%}", flush=True)
            print(f"Action trace: {output_dir / 'actions.csv'}", flush=True)

    if show and hold:
        while p.isConnected(physicsClientId=client):
            time.sleep(0.1)


def episode_predictor(model, deterministic=True):
    """Create a fresh policy memory for a single preview episode."""
    state = None
    episode_start = np.ones(1, dtype=bool)

    def predict(observation):
        nonlocal state
        action, state = model.predict(
            observation, state=state, episode_start=episode_start, deterministic=deterministic,
        )
        episode_start[0] = False
        return action

    return predict


def main():
    parser = argparse.ArgumentParser(description="Visualize a saved policy and record its actions.")
    parser.add_argument("checkpoint", type=Path)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=300)
    duration.add_argument("--until-terminal", action="store_true", help="Disable the episode time limit for evaluation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", type=int, help="Replay an explicit stage from the checkpoint curriculum.")
    parser.add_argument("--scenario-run", type=Path,
                        help="Use a saved test curriculum with --stage, keeping the model's drone settings.")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--free-camera", action="store_true", help="Start with manual camera controls. Press F to toggle tracking.")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/policy_preview"))
    args = parser.parse_args()

    # Keep the single-drone CPU preview lightweight, even if TensorFlow is installed.
    import tensorboard.compat
    tensorboard.compat.notf = True
    import torch
    torch.set_num_threads(1)

    checkpoint = args.checkpoint.resolve()
    model, algorithm = load_policy(checkpoint)
    env, stage = checkpoint_environment(
        checkpoint, model.num_timesteps, "human" if args.show else None, args.stage, args.scenario_run,
    )
    try:
        preview(
            env, episode_predictor(model, deterministic=not args.stochastic),
            args.output, f"{algorithm.upper()} · {model.num_timesteps} steps · {stage}",
            seed=args.seed, max_steps=None if args.until_terminal else args.steps, show=args.show, hold=args.show,
            follow_camera=not args.free_camera,
        )
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def load_policy(checkpoint):
    from stable_baselines3 import PPO, SAC

    checkpoint = Path(checkpoint).resolve()
    run_dir = next((parent for parent in checkpoint.parents if (parent / "run.yaml").is_file()), None)
    if run_dir is None:
        raise ValueError("Select a checkpoint from a training run.")
    with open(run_dir / "run.yaml", encoding="utf-8") as file:
        algorithm = yaml.safe_load(file)["algorithm"]
    models = {"ppo": PPO, "sac": SAC}
    if algorithm == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        models[algorithm] = RecurrentPPO
    return models[algorithm].load(str(checkpoint), device="cpu"), algorithm


if __name__ == "__main__":
    main()
