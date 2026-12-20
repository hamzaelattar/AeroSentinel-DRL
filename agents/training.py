import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from shutil import copyfile

from environment.curriculum import CurriculumDroneEnv, load_curriculum, parse_curriculum, training_distribution

import numpy as np
import torch
import yaml
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv



ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILES = ("city.yaml", "drone.yaml", "rewards.yaml", "curriculum.yaml")
INFO_KEYS = ("coverage", "completed_patrols", "is_success", "remaining_energy_wh",
             "waypoints_reached", "recharges", "end_reason", "episode_reward_components",
             "collision_type", "collision_speed_m_s", "safety_interventions", "minimum_ttc_s",
             "risky_commands", "city_seed", "obstacle_count")


def read_yaml(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_yaml(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    temporary.replace(path)


def resolve_device(requested):
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch {torch.__version__} | CUDA available: {cuda_available}", flush=True)
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    device = "cuda" if requested == "auto" and cuda_available else "cpu" if requested == "auto" else requested
    selected = torch.device(device)
    if selected.type not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu, cuda, cuda:index or auto.")
    if selected.type == "cuda":
        if not cuda_available or (selected.index is not None and selected.index >= torch.cuda.device_count()):
            raise RuntimeError(f"Requested CUDA device {device} is unavailable.")
        torch.ones(1, device=selected)  # Verify that the configured device can execute a tensor operation.
    print(f"Training device: {device}", flush=True)
    return device


def replay_path(checkpoint):
    return checkpoint.with_name(checkpoint.stem + "_replay_buffer.pkl")


def save_checkpoint(model, checkpoint, algorithm):
    model.save(str(checkpoint))
    if algorithm == "sac":
        model.save_replay_buffer(str(replay_path(checkpoint)))
    print(f"Saved {checkpoint}", flush=True)
    return checkpoint


class TrainingCheckpoint(BaseCallback):
    """Save cumulative checkpoints, including the SAC replay buffer."""

    def __init__(self, every, run_dir, algorithm, status):
        super().__init__()
        self.every = every
        self.run_dir = run_dir
        self.algorithm = algorithm
        self.status = status

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            checkpoint = self.run_dir / "checkpoints" / f"step_{self.num_timesteps:09d}.zip"
            save_checkpoint(self.model, checkpoint, self.algorithm)
            self.status.update(timesteps=int(self.num_timesteps), last_checkpoint=str(checkpoint))
            write_yaml(self.run_dir / "status.yaml", self.status)
        return True


def _settings_for_run(configuration, smoke, algorithm):
    settings = dict(configuration)
    if smoke:
        short = configuration["smoke"]
        settings["stage_timesteps"] = [short["timesteps_per_stage"]] * len(configuration["stage_timesteps"])
        settings["total_timesteps"] = sum(settings["stage_timesteps"])
        settings["episode_step_cap"] = short["episode_step_cap"]
        settings.pop("curriculum_gate", None)
        for name in ("checkpoint_every", "eval_every", "eval_episodes"):
            settings[name] = short[name]
        settings["hyperparameters"] = {**configuration["hyperparameters"], **short["hyperparameters"]}
    else:
        settings["episode_step_cap"] = None
    settings.pop("smoke", None)
    settings.pop("resume_from", None)

    budgets = settings["stage_timesteps"]
    if not budgets or any(type(value) is not int or value <= 0 for value in budgets):
        raise ValueError("Configure positive integer stage budgets.")
    if sum(budgets) != settings["total_timesteps"]:
        raise ValueError("The sum of stage_timesteps must equal total_timesteps.")
    policy = "MlpLstmPolicy" if algorithm == "recurrent_ppo" else "MlpPolicy"
    if settings["policy"] != policy:
        raise ValueError(f"Configure {policy} for {algorithm}.")
    if algorithm == "recurrent_ppo":
        hp = settings["hyperparameters"]
        batch = hp["batch_size"]
        if type(batch) is not int or batch < 1:
            raise ValueError("Recurrent batch_size must be a positive integer.")
        # A single valid sample has undefined standard deviation, even with sequence padding.
        if hp.get("normalize_advantage", True) and (batch == 1 or hp["n_steps"] % batch == 1):
            raise ValueError("Advantage normalization requires at least two samples per batch.")
    for name in ("checkpoint_every", "eval_every", "eval_episodes", "torch_num_threads"):
        if type(settings[name]) is not int or settings[name] <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    gate = settings.get("curriculum_gate")
    if gate is not None:
        if "retention_episodes" in gate and (
                type(gate["retention_episodes"]) is not int or gate["retention_episodes"] <= 0
                or not 0 < gate["retention_success_rate"] <= 1):
            raise ValueError("Invalid retention thresholds.")
        if not 0 < gate["success_rate"] <= 1 or type(gate["consecutive_evaluations"]) is not int or gate["consecutive_evaluations"] <= 0:
            raise ValueError("Invalid curriculum gate thresholds.")
    return settings


def _run_curriculum(intermediate_periods, filename="curriculum.yaml"):
    """Insert speed stages without changing the original stages or their evaluation seeds."""
    curriculum = read_yaml(ROOT / "configs" / filename)
    base = curriculum["stages"]
    if set(intermediate_periods) - {stage["name"] for stage in base}:
        raise ValueError("Intermediate periods refer to an unknown stage.")
    expanded, offsets = [], []
    extra_offset = len(base)
    for index, stage in enumerate(base, start=1):
        for period in intermediate_periods.get(stage["name"], []):
            if not stage.get("dynamic_obstacles"):
                raise ValueError("Intermediate periods require moving obstacles.")
            name = f"{stage['name']}_{period:g}s"
            expanded.append(dict(stage, name=name, obstacle_period_s=period))
            extra_offset += 1
            offsets.append(extra_offset)
        expanded.append(stage)
        offsets.append(index)
    curriculum["stages"] = expanded
    return curriculum, offsets


def practice_stages(stages, index, mix):
    """Optionally include moving examples early. Only the current stage is graded."""
    practice = (mix or {}).get("practice", [])
    if set(practice) - {stage.name for stage in stages}:
        raise ValueError("Unknown practice stage.")
    extra = [stage for stage in stages[index:] if stage.name in practice]
    return stages[:index - 1] + extra + [stages[index - 1]]


def _new_run(algorithm, configuration, smoke, run_name, start_stage=1, initial_checkpoint=None):
    settings = _settings_for_run(configuration, smoke, algorithm)
    curriculum, offsets = _run_curriculum(settings.get("intermediate_periods_s", {}),
                                          settings.get("curriculum_file", "curriculum.yaml"))
    if "period_scale" in settings:
        low, high = settings["period_scale"]
        if not 0 < low <= high < float("inf"):
            raise ValueError("Invalid obstacle period scale.")
        for stage in curriculum["stages"]:
            if stage.get("dynamic_obstacles"):
                stage["variation"] = dict(stage["variation"], period_scale=[low, high])
    stages, _, _ = parse_curriculum(curriculum)
    if "mix" in settings:
        training_distribution(stages, settings["mix"])  # Validate before creating run files.
    settings["stage_seed_offsets"] = offsets
    if len(settings["stage_timesteps"]) != len(stages):
        raise ValueError("Configure one budget per curriculum stage.")
    if not 1 <= start_stage <= len(stages):
        raise ValueError("Start stage must be a valid curriculum stage.")
    if start_stage > 1 and initial_checkpoint is None:
        raise ValueError("Starting after stage 1 requires an initialization checkpoint.")
    settings["start_stage"] = start_stage
    if settings.get("curriculum_gate"):
        retention_stages(stages, start_stage, settings)
    settings["initial_checkpoint"] = str(initial_checkpoint) if initial_checkpoint else None
    settings["total_timesteps"] = sum(settings["stage_timesteps"][start_stage - 1:])
    name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_smoke" if smoke else "")
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Run name must be a single directory name.")
    run_dir = (ROOT / settings["model_dir"] / name).resolve()
    log_dir = (ROOT / settings["log_dir"] / name).resolve()
    if run_dir.exists() or log_dir.exists():
        raise FileExistsError(f"Run already exists: {name}")

    mode = settings.get("avoidance_mode")
    if mode is not None and mode not in ("disabled", "monitor", "active"):
        raise ValueError("Invalid avoidance_mode.")
    snapshot = run_dir / "config"
    snapshot.mkdir(parents=True)
    (run_dir / "checkpoints").mkdir()
    log_dir.mkdir(parents=True)
    for filename in CONFIG_FILES:
        copyfile(ROOT / "configs" / filename, snapshot / filename)
    if settings.get("intermediate_periods_s") or settings.get("curriculum_file"):
        write_yaml(snapshot / "curriculum.yaml", curriculum)
    if settings.get("rewards_file"):
        copyfile(ROOT / "configs" / settings["rewards_file"], snapshot / "rewards.yaml")
    if mode is not None or settings.get("motion") or settings.get("policy_altitude_band_m") or settings.get("drone_overrides"):
        drone = read_yaml(snapshot / "drone.yaml")
        for section, changes in settings.get("drone_overrides", {}).items():
            drone[section].update(changes)
        if settings.get("policy_altitude_band_m"):
            low, high = settings["policy_altitude_band_m"]
            drone["flight"].update(policy_altitude=True, min_altitude_m=low, max_altitude_m=high)
        if settings.get("motion"):
            drone["observations"]["motion"] = settings["motion"]
        if mode is not None:
            guard = drone["flight"]["obstacle_avoidance"]
            guard.pop("enabled", None)
            guard["mode"] = mode
        write_yaml(snapshot / "drone.yaml", drone)
    write_yaml(run_dir / "run.yaml", {"algorithm": algorithm, "smoke": smoke, "settings": settings})
    return run_dir, settings


def _resume_run(algorithm, checkpoint):
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    run_dir = next((parent for parent in checkpoint.parents if (parent / "run.yaml").is_file()), None)
    if run_dir is None:
        raise ValueError("Resume from a checkpoint created by this training script.")
    saved = read_yaml(run_dir / "run.yaml")
    if saved["algorithm"] != algorithm:
        raise ValueError("The checkpoint belongs to a different algorithm.")
    return run_dir, saved["settings"], checkpoint


def _make_env(stage, obstacle_settings, regular_width, snapshot, monitor_file, seed, episode_step_cap,
              training_stages=None, mix=None):
    def create():
        return Monitor(CurriculumDroneEnv(
            stage=stage, obstacle_settings=obstacle_settings, regular_street_width_m=regular_width,
            training_stages=training_stages, mix=mix, validation=training_stages is None,
            episode_step_cap=episode_step_cap, city_config_path=snapshot / "city.yaml",
            drone_config_path=snapshot / "drone.yaml", rewards_config_path=snapshot / "rewards.yaml",
        ), filename=str(monitor_file), info_keywords=INFO_KEYS + ("curriculum_stage",))

    env = DummyVecEnv([create])
    env.seed(seed)
    return env


def retention_stages(stages, index, settings):
    """Only require the named source skills and stages passed since a warm start."""
    earlier = stages[:index - 1]
    source = settings["curriculum_gate"].get("retention_before_start")
    if source is None:
        return earlier
    start = settings["start_stage"]
    if set(source) - {stage.name for stage in stages[:start - 1]}:
        raise ValueError("Retention source tasks must precede the starting stage.")
    return [stage for i, stage in enumerate(earlier, 1) if i >= start or stage.name in source]


def _check_retention(model, snapshot, index, settings, seed, stage_logs):
    """Recheck earlier tasks and a clear route only when promotion is possible."""
    stages, obstacles, width = load_curriculum(snapshot / "curriculum.yaml")
    gate = settings["curriculum_gate"]
    count = gate["retention_episodes"]
    checks = retention_stages(stages, index, settings)
    # A clear street tests whether persistent steering has displaced normal navigation.
    street = next((s for s in checks + [stages[index - 1]] if s.static_obstacles and s.route == "edge"), None)
    if street is not None:
        checks.append(replace(street, name="clear_street", static_obstacles=0, dynamic_obstacles=0))
    results = {}
    for number, stage in enumerate(checks):
        start = seed + number * count
        env = _make_env(stage, obstacles, width, snapshot, stage_logs / f"retain_{stage.name}", start, None)
        successes = []
        def collect(local, _global):
            if local["done"]:
                successes.append(local["info"]["is_success"])
        try:
            evaluate_policy(model, env, n_eval_episodes=count, deterministic=True, callback=collect)
        finally:
            env.close()
        rate = float(np.mean(successes))
        results[stage.name] = {"success_rate": rate, "episodes": count, "seed": start}
        print(f"Retention {stage.name}: {sum(successes)}/{count}", flush=True)
    return results


def _evaluate_gate(model, eval_env, settings, seed, stage_index, history, stage_logs, best_dir, snapshot=None):
    """Evaluate the updated policy on a reproducible set of held-out episodes."""
    episode_infos = []

    def collect(local, _global):
        if local["done"]:
            episode_infos.append(local["info"])

    eval_env.seed(seed)
    rewards, lengths = evaluate_policy(
        model, eval_env, n_eval_episodes=settings["eval_episodes"], deterministic=True,
        return_episode_rewards=True, callback=collect,
    )
    success_rate = float(np.mean([info["is_success"] for info in episode_infos]))
    coverage = float(np.mean([info["coverage"] for info in episode_infos]))
    waypoints = float(np.mean([info["waypoints_reached"] for info in episode_infos]))
    mean_reward = float(np.mean(rewards))
    gate = settings["curriculum_gate"]
    previous = [record for record in history if record["stage"] == stage_index]
    streak = (previous[-1]["streak"] if previous else 0) + 1 if success_rate >= gate["success_rate"] else 0
    retention = {}
    if (streak >= gate["consecutive_evaluations"] and stage_index > 1 and gate.get("retention_episodes")):
        retention = _check_retention(model, snapshot, stage_index, settings,
                                     seed + settings["eval_episodes"], stage_logs)
        if any(result["success_rate"] < gate["retention_success_rate"] for result in retention.values()):
            streak = 0
            print("Promotion delayed because a retention check failed.", flush=True)
    record = {
        "seed": seed, "retention": retention,
        "stage": stage_index, "timesteps": int(model.num_timesteps),
        "success_rate": success_rate, "mean_coverage": coverage, "mean_waypoints": waypoints,
        "mean_reward": mean_reward, "streak": streak,
        "passed": streak >= gate["consecutive_evaluations"],
        "end_reasons": {reason: sum(info["end_reason"] == reason for info in episode_infos)
                        for reason in sorted({info["end_reason"] for info in episode_infos})},
        "collision_types": {kind: sum(info["collision_type"] == kind for info in episode_infos)
                            for kind in sorted({info["collision_type"] for info in episode_infos if info["collision_type"]})},
        "mean_risky_commands": float(np.mean([info["risky_commands"] for info in episode_infos])),
        "mean_safety_interventions": float(np.mean([info["safety_interventions"] for info in episode_infos])),
        "rewards": [float(value) for value in rewards],
        "lengths": [int(value) for value in lengths],
    }
    if not previous or (success_rate, mean_reward) > max(
            (item["success_rate"], item["mean_reward"]) for item in previous):
        model.save(str(best_dir / "best_model.zip"))
    records = previous + [record]
    np.savez(stage_logs / "evaluations.npz",
             timesteps=[item["timesteps"] for item in records],
             results=[item["rewards"] for item in records],
             ep_lengths=[item["lengths"] for item in records],
             success_rate=[item["success_rate"] for item in records])
    if hasattr(model, "_logger"):
        for key in ("success_rate", "mean_coverage", "mean_waypoints", "mean_reward",
                    "mean_risky_commands", "mean_safety_interventions"):
            model.logger.record("eval/" + key, record[key])
        model.logger.record("eval/mean_ep_length", float(np.mean(lengths)))
        model.logger.dump(model.num_timesteps)
    print(f"Gate stage {stage_index}: success {success_rate:.0%}, coverage {coverage:.0%}, "
          f"waypoints {waypoints:.1f}, streak {streak}/{gate['consecutive_evaluations']}, "
          f"ends {record['end_reasons']}, contacts {record['collision_types']}", flush=True)
    return record


def initialize_actor(policy, source):
    """Copy the recurrent actor only. The value branch must keep its own fresh encoder."""
    if policy.share_features_extractor or policy.lstm_critic is None:
        raise ValueError("Actor transfer requires independent feature extractors and critic LSTM.")
    if policy.observation_space.shape != source.observation_space.shape:
        raise ValueError("Actor transfer requires identical observations.")
    policy.pi_features_extractor.load_state_dict(source.pi_features_extractor.state_dict())
    policy.lstm_actor.load_state_dict(source.lstm_actor.state_dict())
    policy.mlp_extractor.policy_net.load_state_dict(source.mlp_extractor.policy_net.state_dict())
    policy.action_net.load_state_dict(source.action_net.state_dict())
    with torch.no_grad():
        policy.log_std.copy_(source.log_std)


def initialize_ppo_policy(policy, source, motion=False):
    """New motion inputs start neutral while the original actor and critic stay intact."""
    state = source.state_dict()
    if motion and policy.observation_space.shape != source.observation_space.shape:
        from environment.lidar_motion import LidarMotion
        from environment.observations import OBSERVATION_SIZE
        if (source.observation_space.shape != (OBSERVATION_SIZE,) or
                policy.observation_space.shape != (OBSERVATION_SIZE + LidarMotion.size,)):
            raise ValueError("Unexpected PPO observation shapes for motion transfer.")
        if hasattr(policy, "lstm_actor"):
            # Keep the new encoder trainable, but start with identical actions and values.
            # SB3 registers the shared encoder under three names in its state dict.
            for key, tensor in policy.state_dict().items():
                if "_extractor.motion." in key:
                    state[key] = tensor
            width = policy.features_dim - source.features_dim
            if width <= 0:
                raise ValueError("Expected an additional motion encoder.")
            for branch in ("lstm_actor", "lstm_critic"):
                key = f"{branch}.weight_ih_l0"
                state[key] = torch.nn.functional.pad(state[key], (0, width))
        else:
            for branch in ("policy_net", "value_net"):
                key = f"mlp_extractor.{branch}.0.weight"
                state[key] = torch.nn.functional.pad(state[key], (0, LidarMotion.size))
    policy.load_state_dict(state)


def train(algorithm, model_class, config_path, smoke=False, resume=None, run_name=None,
          device_override=None, stop_after_stage=None, initial_checkpoint=None, start_stage=1, mix=None,
          rewards=None, encoder=None):
    configuration = read_yaml(config_path)
    resume = resume or configuration.get("resume_from")
    if resume and (rewards or encoder):
        raise ValueError("Resume uses the original rewards and encoder.")
    if rewards:
        configuration["rewards_file"] = str(Path(rewards).resolve())
    if encoder:
        configuration["encoder"] = read_yaml(encoder)
        motion_config = configuration["encoder"].pop("motion_config", None)
        if motion_config:
            configuration["motion"] = read_yaml(Path(encoder).parent / motion_config)["motion"]
    if mix is not None:
        if resume:
            raise ValueError("Resume uses the saved training distribution. Omit --mix.")
        configuration["mix"] = read_yaml(mix)
    if resume and (initial_checkpoint is not None or start_stage != 1):
        raise ValueError("Resume uses the original run settings; initialization starts a new run.")
    if initial_checkpoint is not None:
        if algorithm not in ("ppo", "recurrent_ppo"):
            raise ValueError("Weight initialization is available for PPO and RecurrentPPO.")
        _, _, initial_checkpoint = _resume_run(algorithm, initial_checkpoint)
    if resume:
        run_dir, settings, checkpoint = _resume_run(algorithm, resume)
    else:
        run_dir, settings = _new_run(algorithm, configuration, smoke, run_name, start_stage, initial_checkpoint)
        checkpoint = None

    if algorithm in ("ppo", "recurrent_ppo"):
        rollout = settings["hyperparameters"]["n_steps"]
        if (any(budget % rollout for budget in settings["stage_timesteps"])
                or settings["checkpoint_every"] % rollout
                or settings.get("curriculum_gate") and settings["eval_every"] % rollout):
            raise ValueError("PPO stage budgets and checkpoint frequency must be multiples of n_steps.")

    device = resolve_device(device_override or settings["device"])
    seed = settings["seed"]
    torch.set_num_threads(settings["torch_num_threads"])
    set_random_seed(seed, using_cuda=device.startswith("cuda"))
    snapshot = run_dir / "config"
    stages, obstacle_settings, regular_width = load_curriculum(snapshot / "curriculum.yaml")
    start_stage = settings.get("start_stage", 1)
    if len(settings["stage_timesteps"]) != len(stages):
        raise ValueError("Configure one budget per curriculum stage.")
    if stop_after_stage is not None and not start_stage <= stop_after_stage <= len(stages):
        raise ValueError("Stop stage must be within the active curriculum.")
    log_dir = (ROOT / settings["log_dir"] / run_dir.name).resolve()
    tensorboard_dir = log_dir / "tensorboard"

    model = None
    status = {
        "algorithm": algorithm, "device": device, "state": "started",
        "timesteps": 0, "total_timesteps": settings["total_timesteps"], "stage": None,
        "last_checkpoint": None, "log_directory": str(log_dir),
        "initial_checkpoint": settings.get("initial_checkpoint"), "start_stage": start_stage,
        "number_of_stages": len(stages),
    }
    train_env = None
    eval_env = None
    try:
        if checkpoint is not None:
            model = model_class.load(str(checkpoint), device=device, tensorboard_log=str(tensorboard_dir))
            if algorithm == "sac":
                if not replay_path(checkpoint).is_file():
                    raise FileNotFoundError(f"SAC replay buffer is missing: {replay_path(checkpoint)}")
                model.load_replay_buffer(str(replay_path(checkpoint)))
            status.update(timesteps=int(model.num_timesteps), last_checkpoint=str(checkpoint))
            print(f"Resuming from timestep {model.num_timesteps}", flush=True)

        gate = settings.get("curriculum_gate")
        history_path = run_dir / "curriculum_progress.yaml"
        history = read_yaml(history_path) if checkpoint is not None and gate and history_path.exists() else []
        history = [record for record in history if record["timesteps"] <= model.num_timesteps] if model is not None else []
        if gate:
            write_yaml(history_path, history)
        target = 0
        for index, (stage, budget) in enumerate(zip(stages, settings["stage_timesteps"]), start=1):
            if index < start_stage:
                continue
            current = 0 if model is None else model.num_timesteps
            if gate:
                passed = next((record for record in history if record["stage"] == index and record["passed"]), None)
                if passed:
                    target = passed["timesteps"]
                    continue
                target += budget
            else:
                target += budget
                if current >= target:
                    continue
            stage_name = f"{index:02d}_{stage.name}"
            segment = f"from_{current:09d}"
            stage_logs = log_dir / stage_name / segment
            best_dir = run_dir / stage_name / segment / "best"
            stage_logs.mkdir(parents=True, exist_ok=True)
            best_dir.mkdir(parents=True, exist_ok=True)
            print(f"Stage {index}/{len(stages)}: {stage.name} | {current} -> {target}", flush=True)
            status.update(state="running", timesteps=int(current), stage=stage_name, stage_target=target)
            if gate:
                status.update(success_rate=None, mean_coverage=None, mean_waypoints=None, gate_streak=0)
            write_yaml(run_dir / "status.yaml", status)

            offsets = settings.get("stage_seed_offsets")
            stage_seed = seed + (offsets[index - 1] if offsets else index)
            eval_seed = stage_seed + 10000
            train_env = _make_env(stage, obstacle_settings, regular_width, snapshot, stage_logs / "train",
                                  stage_seed, settings["episode_step_cap"],
                                  training_stages=practice_stages(stages, index, settings.get("mix")),
                                  mix=settings.get("mix"))
            # Keep the gate specific to the current stage, even during mixed training.
            eval_env = _make_env(stage, obstacle_settings, regular_width, snapshot, stage_logs / "eval",
                                 eval_seed, settings["episode_step_cap"])
            if model is None:
                hyperparameters = dict(settings["hyperparameters"])
                if settings.get("encoder") or settings.get("local_lidar"):
                    from agents.lidar_encoder import LidarEncoder, LocalLidarEncoder
                    local = settings.get("local_lidar")
                    hyperparameters["policy_kwargs"] = dict(
                        hyperparameters["policy_kwargs"],
                        features_extractor_class=LocalLidarEncoder if local else LidarEncoder,
                        features_extractor_kwargs=local or settings["encoder"])
                model = model_class(
                    settings["policy"], train_env, seed=seed, device=device, verbose=1,
                    tensorboard_log=str(tensorboard_dir), **hyperparameters,
                )
                if initial_checkpoint is not None:
                    source_model = model_class.load(str(initial_checkpoint), device="cpu")
                    if settings.get("reset_critic"):
                        initialize_actor(model.policy, source_model.policy)
                        print("Actor restored with a new independent critic.", flush=True)
                    else:
                        initialize_ppo_policy(model.policy, source_model.policy, motion=bool(settings.get("motion")))
                    del source_model
                    print(f"Initialized {algorithm} weights from {initial_checkpoint} with fresh optimizer.", flush=True)
            else:
                model.set_env(train_env)

            if gate:
                # Only evaluate after PPO has finished updating on the rollout.
                passed = False
                stage_start = target - budget
                while True:
                    current_step = model.num_timesteps
                    evaluated = any(record["stage"] == index and record["timesteps"] == current_step
                                    for record in history)
                    stage_steps = current_step - stage_start
                    due = stage_steps > 0 and (stage_steps % settings["eval_every"] == 0 or current_step == target)
                    # Resume an interrupted evaluation without training past its checkpoint.
                    if evaluated or not due:
                        if current_step >= target:
                            break
                        remaining_to_eval = settings["eval_every"] - stage_steps % settings["eval_every"]
                        chunk = min(remaining_to_eval, target - current_step)
                        callback = None
                        if settings["checkpoint_every"] < settings["eval_every"]:
                            callback = TrainingCheckpoint(settings["checkpoint_every"], run_dir, algorithm, status)
                        model.learn(total_timesteps=chunk, callback=callback,
                                    reset_num_timesteps=False, tb_log_name=algorithm)
                    gate_checkpoint = run_dir / "checkpoints" / f"stage_{index:02d}_eval_{model.num_timesteps:09d}.zip"
                    save_checkpoint(model, gate_checkpoint, algorithm)
                    status.update(timesteps=int(model.num_timesteps), last_checkpoint=str(gate_checkpoint),
                                  state="evaluating")
                    write_yaml(run_dir / "status.yaml", status)
                    if "validation_seed" in gate:
                        # A fixed validation set lets us compare checkpoints under the same conditions.
                        # Independent test seeds are reserved outside the training loop.
                        stride = settings["eval_episodes"] + len(stages) * gate.get("retention_episodes", 0)
                        batch_index = index - 1 if gate.get("fixed_validation") else len(history)
                        eval_seed = gate["validation_seed"] + batch_index * stride
                    record = _evaluate_gate(model, eval_env, settings, eval_seed,
                                            index, history, stage_logs, best_dir, snapshot)
                    history.append(record)
                    write_yaml(history_path, history)
                    status.update(state="running", success_rate=record["success_rate"],
                                  mean_coverage=record["mean_coverage"], mean_waypoints=record["mean_waypoints"],
                                  gate_streak=record["streak"], retention=record["retention"])
                    write_yaml(run_dir / "status.yaml", status)
                    if record["passed"]:
                        passed = True
                        break
                if not passed:
                    status.update(state="curriculum_blocked", reason="Stage budget exhausted without meeting success gate.")
                    write_yaml(run_dir / "status.yaml", status)
                    print(f"Stopped at stage {index}: success gate not met.", flush=True)
                    return status["last_checkpoint"]
                target = int(model.num_timesteps)
            else:
                callbacks = [
                    TrainingCheckpoint(settings["checkpoint_every"], run_dir, algorithm, status),
                    EvalCallback(
                        eval_env, eval_freq=settings["eval_every"], n_eval_episodes=settings["eval_episodes"],
                        best_model_save_path=str(best_dir), log_path=str(stage_logs), deterministic=True,
                        verbose=1,
                    ),
                ]
                model.learn(
                    total_timesteps=target - current, callback=callbacks, reset_num_timesteps=False,
                    tb_log_name=algorithm,
                )

            stage_checkpoint = run_dir / "checkpoints" / f"stage_{index:02d}_end_{model.num_timesteps:09d}.zip"
            save_checkpoint(model, stage_checkpoint, algorithm)
            status.update(timesteps=int(model.num_timesteps), last_checkpoint=str(stage_checkpoint))
            write_yaml(run_dir / "status.yaml", status)
            train_env.close()
            eval_env.close()
            train_env = None
            eval_env = None

            if stop_after_stage == index and index < len(stages):
                status["state"] = "paused"
                write_yaml(run_dir / "status.yaml", status)
                print(f"Paused after stage {index}. Resume from {stage_checkpoint}", flush=True)
                return stage_checkpoint

        final = run_dir / "final.zip"
        if model is None:
            raise RuntimeError("No model was created.")
        save_checkpoint(model, final, algorithm)
        status.update(state="completed", timesteps=int(model.num_timesteps), last_checkpoint=str(final))
        write_yaml(run_dir / "status.yaml", status)
        print(f"Training finished: {model.num_timesteps} timesteps", flush=True)
        return final

    except KeyboardInterrupt:
        if model is not None:
            interrupted = run_dir / "checkpoints" / f"interrupted_{model.num_timesteps:09d}.zip"
            save_checkpoint(model, interrupted, algorithm)
            status.update(state="paused", timesteps=int(model.num_timesteps), last_checkpoint=str(interrupted))
        else:
            status["state"] = "paused"
        write_yaml(run_dir / "status.yaml", status)
        return status["last_checkpoint"]
    except BaseException as error:
        status.update(state="failed", error=str(error))
        write_yaml(run_dir / "status.yaml", status)
        raise
    finally:
        if train_env is not None:
            train_env.close()
        if eval_env is not None:
            eval_env.close()
        if model is not None and hasattr(model, "_logger"):
            model.logger.close()


def main(algorithm, model_class):
    parser = argparse.ArgumentParser(description=f"Train {algorithm.upper()} across configured curriculum stages.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / f"{algorithm}.yaml")
    parser.add_argument("--rewards", type=Path, help="Override the reward YAML for a new experiment.")
    parser.add_argument("--encoder", type=Path, help="Optional LiDAR and navigation encoder YAML.")
    parser.add_argument("--mix", type=Path, help="YAML distribution for training on current and previous stages.")
    parser.add_argument("--smoke", action="store_true", help="Run the short verification curriculum.")
    parser.add_argument("--resume", type=Path, help="Resume from a saved training checkpoint.")
    parser.add_argument("--run-name", help="Directory name for a new experiment.")
    parser.add_argument("--device", help="Override the configured CPU or CUDA device.")
    parser.add_argument("--stop-after-stage", type=int, help="Pause after this curriculum stage.")
    parser.add_argument("--init-from", type=Path, help="Initialize a new PPO run with policy weights from a checkpoint.")
    parser.add_argument("--start-stage", type=int, default=1, help="First stage of a new initialized run (1-based).")
    args = parser.parse_args()
    train(algorithm, model_class, args.config, args.smoke, args.resume, args.run_name,
          args.device, args.stop_after_stage, args.init_from, args.start_stage, args.mix, args.rewards, args.encoder)
