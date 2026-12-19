import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pybullet as p
import yaml

from environment.curriculum import CurriculumDroneEnv, load_curriculum


def checkpoint_environment(checkpoint, timesteps, render_mode=None):
    """Recreate the curriculum stage and saved environment configuration."""
    checkpoint = Path(checkpoint).resolve()
    run_dir = next((parent for parent in checkpoint.parents if (parent / "run.yaml").is_file()), None)
    if run_dir is None:
        raise ValueError("Select a checkpoint from a training run.")
    with open(run_dir / "run.yaml", encoding="utf-8") as file:
        run = yaml.safe_load(file)
    snapshot = run_dir / "config"
    stages, obstacles, street_width = load_curriculum(snapshot / "curriculum.yaml")
    boundaries = np.cumsum(run["settings"]["stage_timesteps"])
    index = min(int(np.searchsorted(boundaries, timesteps, side="left")), len(stages) - 1)
    env = CurriculumDroneEnv(
        stages[index], obstacles, street_width, render_mode=render_mode,
        city_config_path=snapshot / "city.yaml", drone_config_path=snapshot / "drone.yaml",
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


def preview(env, predict, output_dir, label, seed=42, max_steps=300, show=False, hold=False):
    """Record the actual selected actions of a policy during a fresh rollout."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    observation, _ = env.reset(seed=seed)
    client = env.simulation.client_id
    previous = env.mission.position
    trajectory = []
    text_id = -1
    target_id = -1
    reason = "preview_limit"
    period = env.physics_steps_per_action * env.physics_timestep

    try:
        for step in range(max_steps):
            action = np.asarray(predict(observation), dtype=float)
            command = np.clip(action, -1, 1) * env.action_limits
            observation, reward, terminated, truncated, info = env.step(action)
            position = env.mission.position
            target = env.mission.target
            trajectory.append({
                "step": step + 1, "time_s": info["elapsed_seconds"],
                "action_vx": action[0], "action_vy": action[1], "action_vz": action[2], "action_yaw": action[3],
                "vx_m_s": command[0], "vy_m_s": command[1], "vz_m_s": command[2],
                "yaw_rate_rad_s": command[3], "x_m": position[0], "y_m": position[1], "z_m": position[2],
                "reward": reward, "coverage": info["coverage"], "state": info["mission_state"],
            })

            if show:
                p.addUserDebugLine(previous, position, (0.15, 0.65, 1), lineWidth=2, physicsClientId=client)
                p.resetDebugVisualizerCamera(32, 35, -55, position, physicsClientId=client)
                if target is not None:
                    target_id = p.addUserDebugLine(
                        position, target, (0.15, 0.85, 0.25), lineWidth=2,
                        replaceItemUniqueId=target_id, physicsClientId=client,
                    )
                text = f"vx {command[0]:+.2f}  vy {command[1]:+.2f}  vz {command[2]:+.2f}  yaw {command[3]:+.2f}"
                text_id = p.addUserDebugText(
                    text, (position[0], position[1], position[2] + 3),
                    textColorRGB=(1, 1, 0.25), textSize=1.25, replaceItemUniqueId=text_id, physicsClientId=client,
                )
                time.sleep(period)
            previous = position
            if terminated or truncated:
                reason = info["end_reason"]
                break
    finally:
        if trajectory:
            with (output_dir / "actions.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(trajectory[0]))
                writer.writeheader()
                writer.writerows(trajectory)
            _plot_trace(env, trajectory, output_dir / "actions.png", label)
            print(f"Steps: {len(trajectory)} | End: {reason} | Coverage: {trajectory[-1]['coverage']:.1%}", flush=True)
            print(f"Action trace: {output_dir / 'actions.csv'}", flush=True)

    if show and hold:
        while p.isConnected(physicsClientId=client):
            time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description="Visualize a saved policy and record its actions.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/policy_preview"))
    args = parser.parse_args()

    from stable_baselines3 import PPO, SAC

    checkpoint = args.checkpoint.resolve()
    run_dir = next((parent for parent in checkpoint.parents if (parent / "run.yaml").is_file()), None)
    if run_dir is None:
        raise ValueError("Select a checkpoint from a training run.")
    with open(run_dir / "run.yaml", encoding="utf-8") as file:
        algorithm = yaml.safe_load(file)["algorithm"]
    model = (PPO if algorithm == "ppo" else SAC).load(str(checkpoint), device="cpu")
    env, stage = checkpoint_environment(checkpoint, model.num_timesteps, "human" if args.show else None)
    try:
        preview(
            env, lambda obs: model.predict(obs, deterministic=not args.stochastic)[0],
            args.output, f"{algorithm.upper()} · {model.num_timesteps} steps · {stage}",
            seed=args.seed, max_steps=args.steps, show=args.show, hold=args.show,
        )
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
