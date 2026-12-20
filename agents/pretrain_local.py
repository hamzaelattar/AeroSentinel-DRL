"""Initialize a small residual PPO actor by searching its weights in PyBullet."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import tensorboard.compat

tensorboard.compat.notf = True

import torch
from stable_baselines3 import PPO

from agents.lidar_encoder import LocalLidarEncoder
from agents.training import _new_run, read_yaml, write_yaml
from environment.curriculum import CurriculumDroneEnv, load_curriculum


def encounters(snapshot, settings):
    """One obstacle on a short out-and-back route. Keep the real dynamics and sensors."""
    stages, obstacles, width = load_curriculum(snapshot / "curriculum.yaml")
    by_name = {stage.name: stage for stage in stages}
    for name in settings["stages"]:
        stage = by_name[name]
        moving = int(stage.dynamic_obstacles > 0)
        task = replace(stage, route="edge", short_route_m=settings["route_m"],
                       max_episode_steps=settings["max_steps"], static_obstacles=1 - moving,
                       dynamic_obstacles=moving, variation=dict(stage.variation, clear_probability=0))
        yield CurriculumDroneEnv(
            task, obstacles, width, city_config_path=snapshot / "city.yaml",
            drone_config_path=snapshot / "drone.yaml", rewards_config_path=snapshot / "rewards.yaml")


def episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    total = 0.0
    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return total, int(info["is_success"]), info["episode_steps"]


def search(model, envs, search_config, seed, output):
    """Fit the sampling distribution to the best returns on shared training seeds."""
    rng = np.random.default_rng(seed)
    weights = model.policy.action_net.weight
    mean = np.zeros(tuple(weights.shape))
    std = np.full_like(mean, search_config["initial_std"])
    count, elite = search_config["population"], search_config["elite"]
    if not 1 <= elite < count or not envs or search_config["generations"] < 1:
        raise ValueError("Use at least one task, generation and elite and a larger population.")
    progress = []
    steps = 0
    for generation in range(search_config["generations"]):
        seeds = rng.integers(0, 500000, size=len(envs)).tolist()
        candidates = rng.normal(mean, std, size=(count, *mean.shape))
        candidates[0] = mean
        scores = []
        for i, candidate in enumerate(candidates):
            with torch.no_grad():
                weights.copy_(torch.as_tensor(candidate))
            runs = [episode(env, model, s) for env, s in zip(envs, seeds)]
            steps += sum(row[2] for row in runs)
            scores.append(float(np.mean([row[0] for row in runs])))
            wins = sum(row[1] for row in runs)
            print(f"Generation {generation+1} candidate {i+1}/{count} "
                  f"reward={scores[-1]:.3f} successes={wins}/{len(envs)} steps={steps}", flush=True)
        selected = candidates[np.argsort(scores)[-elite:]]
        mean = selected.mean(axis=0)
        std = np.maximum(selected.std(axis=0), search_config["min_std"])
        progress.append(dict(seeds=seeds, scores=scores, steps=steps, mean=mean.tolist()))
        write_yaml(output / "pretraining.yaml", progress)
        with torch.no_grad():
            weights.copy_(torch.as_tensor(mean))
        model.save(output / "checkpoints" / f"generation_{generation+1:02d}.zip")


def pretrain(config, run_name, smoke=False):
    settings = read_yaml(config)
    # There is no curriculum promotion during this separate parameter search.
    settings.pop("curriculum_gate", None)
    settings["device"] = "cpu"
    run, cfg = _new_run("ppo", settings, smoke, run_name)
    options = dict(cfg["pretrain"])
    if smoke:
        options.update(population=2, generations=1, elite=1, max_steps=3)
    torch.set_num_threads(cfg["torch_num_threads"])
    envs = list(encounters(run / "config", options))
    try:
        if any(env.avoidance.active for env in envs):
            raise ValueError("Pretraining requires unassisted control.")
        hp = dict(cfg["hyperparameters"])
        hp["policy_kwargs"] = dict(hp["policy_kwargs"], features_extractor_class=LocalLidarEncoder,
                                   features_extractor_kwargs=cfg["local_lidar"])
        # Each trial has a different parameter vector. PPO gradient updates follow on CUDA.
        model = PPO(cfg["policy"], envs[0], device="cpu", seed=cfg["seed"], **hp)
        search(model, envs, options, cfg["seed"], run)
        model.save(run / "checkpoints" / "initial.zip")
        print(f"Saved {run}/checkpoints/initial.zip", flush=True)
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_local.yaml"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--smoke", action="store_true")
    pretrain(**vars(parser.parse_args()))
