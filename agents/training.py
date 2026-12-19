import argparse
from datetime import datetime
from pathlib import Path
from shutil import copyfile

from environment.curriculum import CurriculumDroneEnv, load_curriculum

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
             "waypoints_reached", "recharges", "end_reason", "episode_reward_components")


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


def _settings_for_run(configuration, smoke):
    settings = dict(configuration)
    if smoke:
        short = configuration["smoke"]
        settings["stage_timesteps"] = [short["timesteps_per_stage"]] * 6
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
    if len(budgets) != 6 or any(type(value) is not int or value <= 0 for value in budgets):
        raise ValueError("Configure six positive integer stage budgets.")
    if sum(budgets) != settings["total_timesteps"]:
        raise ValueError("The sum of stage_timesteps must equal total_timesteps.")
    if settings["policy"] != "MlpPolicy":
        raise ValueError("Configure MlpPolicy for the 110-element observation vector.")
    for name in ("checkpoint_every", "eval_every", "eval_episodes", "torch_num_threads"):
        if type(settings[name]) is not int or settings[name] <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    gate = settings.get("curriculum_gate")
    if gate is not None:
        if not 0 < gate["success_rate"] <= 1 or type(gate["consecutive_evaluations"]) is not int or gate["consecutive_evaluations"] <= 0:
            raise ValueError("Invalid curriculum gate thresholds.")
    return settings


def _new_run(algorithm, configuration, smoke, run_name):
    settings = _settings_for_run(configuration, smoke)
    name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_smoke" if smoke else "")
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Run name must be a single directory name.")
    run_dir = (ROOT / settings["model_dir"] / name).resolve()
    log_dir = (ROOT / settings["log_dir"] / name).resolve()
    if run_dir.exists() or log_dir.exists():
        raise FileExistsError(f"Run already exists: {name}")

    snapshot = run_dir / "config"
    snapshot.mkdir(parents=True)
    (run_dir / "checkpoints").mkdir()
    log_dir.mkdir(parents=True)
    for filename in CONFIG_FILES:
        copyfile(ROOT / "configs" / filename, snapshot / filename)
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


def _make_env(stage, obstacle_settings, regular_width, snapshot, monitor_file, seed, episode_step_cap):
    def create():
        return Monitor(CurriculumDroneEnv(
            stage=stage, obstacle_settings=obstacle_settings, regular_street_width_m=regular_width,
            episode_step_cap=episode_step_cap, city_config_path=snapshot / "city.yaml",
            drone_config_path=snapshot / "drone.yaml", rewards_config_path=snapshot / "rewards.yaml",
        ), filename=str(monitor_file), info_keywords=INFO_KEYS)

    env = DummyVecEnv([create])
    env.seed(seed)
    return env


def _evaluate_gate(model, eval_env, settings, seed, stage_index, history, stage_logs, best_dir):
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
    record = {
        "stage": stage_index, "timesteps": int(model.num_timesteps),
        "success_rate": success_rate, "mean_coverage": coverage, "mean_waypoints": waypoints,
        "mean_reward": mean_reward, "streak": streak,
        "passed": streak >= gate["consecutive_evaluations"],
        "end_reasons": {reason: sum(info["end_reason"] == reason for info in episode_infos)
                        for reason in sorted({info["end_reason"] for info in episode_infos})},
        "rewards": [float(value) for value in rewards],
        "lengths": [int(value) for value in lengths],
    }
    if not previous or mean_reward > max(item["mean_reward"] for item in previous):
        model.save(str(best_dir / "best_model.zip"))
    records = previous + [record]
    np.savez(stage_logs / "evaluations.npz",
             timesteps=[item["timesteps"] for item in records],
             results=[item["rewards"] for item in records],
             ep_lengths=[item["lengths"] for item in records],
             success_rate=[item["success_rate"] for item in records])
    if hasattr(model, "_logger"):
        for key in ("success_rate", "mean_coverage", "mean_waypoints", "mean_reward"):
            model.logger.record("eval/" + key, record[key])
        model.logger.record("eval/mean_ep_length", float(np.mean(lengths)))
        model.logger.dump(model.num_timesteps)
    print(f"Gate stage {stage_index}: success {success_rate:.0%}, coverage {coverage:.0%}, "
          f"waypoints {waypoints:.1f}, streak {streak}/{gate['consecutive_evaluations']}, "
          f"ends {record['end_reasons']}", flush=True)
    return record


def train(algorithm, model_class, config_path, smoke=False, resume=None, run_name=None,
          device_override=None, stop_after_stage=None):
    configuration = read_yaml(config_path)
    resume = resume or configuration.get("resume_from")
    if resume:
        run_dir, settings, checkpoint = _resume_run(algorithm, resume)
    else:
        run_dir, settings = _new_run(algorithm, configuration, smoke, run_name)
        checkpoint = None

    if algorithm == "ppo":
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
    log_dir = (ROOT / settings["log_dir"] / run_dir.name).resolve()
    tensorboard_dir = log_dir / "tensorboard"

    model = None
    status = {
        "algorithm": algorithm, "device": device, "state": "started",
        "timesteps": 0, "total_timesteps": settings["total_timesteps"], "stage": None,
        "last_checkpoint": None, "log_directory": str(log_dir),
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
            print(f"Stage {index}/6: {stage.name} | {current} -> {target}", flush=True)
            status.update(state="running", timesteps=int(current), stage=stage_name, stage_target=target)
            if gate:
                status.update(success_rate=None, mean_coverage=None, mean_waypoints=None, gate_streak=0)
            write_yaml(run_dir / "status.yaml", status)

            train_env = _make_env(stage, obstacle_settings, regular_width, snapshot, stage_logs / "train",
                                  seed + index, settings["episode_step_cap"])
            eval_env = _make_env(stage, obstacle_settings, regular_width, snapshot, stage_logs / "eval",
                                 seed + 10000 + index, settings["episode_step_cap"])
            if model is None:
                model = model_class(
                    settings["policy"], train_env, seed=seed, device=device, verbose=1,
                    tensorboard_log=str(tensorboard_dir), **settings["hyperparameters"],
                )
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
                    record = _evaluate_gate(model, eval_env, settings, seed + 10000 + index,
                                            index, history, stage_logs, best_dir)
                    history.append(record)
                    write_yaml(history_path, history)
                    status.update(state="running", success_rate=record["success_rate"],
                                  mean_coverage=record["mean_coverage"], mean_waypoints=record["mean_waypoints"],
                                  gate_streak=record["streak"])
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
    parser = argparse.ArgumentParser(description=f"Train {algorithm.upper()} across six curriculum stages.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / f"{algorithm}.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run the short verification curriculum.")
    parser.add_argument("--resume", type=Path, help="Resume from a saved training checkpoint.")
    parser.add_argument("--run-name", help="Directory name for a new experiment.")
    parser.add_argument("--device", help="Override the configured CPU or CUDA device.")
    parser.add_argument("--stop-after-stage", type=int, choices=range(1, 7), help="Pause after this curriculum stage.")
    args = parser.parse_args()
    train(algorithm, model_class, args.config, args.smoke, args.resume, args.run_name, args.device, args.stop_after_stage)
