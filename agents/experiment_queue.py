"""Run training jobs concurrently or in sequence. Replay held-out missions on one CPU worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
FINISHED = {"completed", "curriculum_blocked"}


def read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def wait_for_training(run, interval):
    previous = None
    while True:
        status = read(run / "status.yaml")
        state = status["state"]
        current = (state, status["timesteps"])
        if current != previous:
            print(run.name, *current, flush=True)
            previous = current
        if state in FINISHED:
            return
        if state not in {"started", "running", "evaluating"}:
            raise RuntimeError(f"{run.name} is {state}. Queue stopped.")
        time.sleep(interval)


def best_checkpoint(run):
    """Use the training evaluations only. Never select on the reserved test seeds."""
    records = read(run / "curriculum_progress.yaml")
    best = max(records, key=lambda r: (r["stage"], r["success_rate"], r["mean_reward"]))
    filename = f"stage_{best['stage']:02d}_eval_{best['timesteps']:09d}.zip"
    checkpoint = run / "checkpoints" / filename
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def run_command(module, args, log):
    print(f"Starting {module}, log at {log}", flush=True)
    env = os.environ.copy()
    if module == "evaluation.compare_models":
        # Leave CPU capacity for PyBullet in the concurrent training process.
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with log.open("x", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-B", "-u", "-m", module, *args],
                       cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def append_results(output, name):
    """The single CPU worker publishes each finished condition as soon as it is available."""
    records = json.loads((output / name / "summary.json").read_text(encoding="utf-8"))
    with (output / "comparison.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(["run", "checkpoint", "scenario", "braking", "variant", "first_seed",
                             "successes", "episodes", "success_rate", "coverage", "collisions",
                             "recharges", "mean_interventions"])
        for row in records:
            checkpoint = Path(row["checkpoint"])
            writer.writerow([checkpoint.parents[1].name, checkpoint.name, row["stage"], row["avoidance"],
                             row["variant"], row["first_seed"], row["successes"], row["episodes"],
                             row["successes"] / row["episodes"], row["mean_coverage"],
                             row["end_reasons"].get("collision", 0), row["total_recharges"],
                             row["mean_interventions"]])


def benchmark(config, run, output):
    checkpoint = best_checkpoint(run)
    print(f"Testing {checkpoint}", flush=True)
    for case in config["benchmarks"]:
        name = f"{run.name}_stage_{case['stage']}_{case['avoidance']}"
        args = [checkpoint, "--scenario-run", config.get("wait_for") or run, "--stage", str(case["stage"]),
                "--seed", str(case["seed"]), "--episodes", str(config["episodes"]),
                "--avoidance", case["avoidance"], "--output", output / name]
        if case.get("mask_motion"):
            args.append("--mask-motion")
        run_command("evaluation.compare_models", args, output / (name + ".log"))
        append_results(output, name)


def train_job(config, job, output):
    name = job["name"]
    args = ["--config", config["training_config"], "--init-from", config["initial_checkpoint"],
            "--start-stage", str(config["start_stage"]), "--run-name", name]
    if job.get("encoder"):
        args += ["--encoder", job["encoder"]]
    run_command("agents.train_recurrent_ppo", args, output / (name + ".log"))
    training = read(ROOT / config["training_config"])
    run = ROOT / training["model_dir"] / name
    wait_for_training(run, config["poll_seconds"])
    return run


def ready_runs(config, baseline, output):
    """Yield each run for independent testing only after its training finishes."""
    def wait_baseline():
        wait_for_training(baseline, config["poll_seconds"])
        return baseline

    if not config.get("parallel_training", False):
        if baseline is not None:
            yield wait_baseline()
        for job in config["runs"]:
            yield train_job(config, job, output)
        return

    # Threads only supervise processes. Each training process has its own RNG and CUDA context.
    with ThreadPoolExecutor(max_workers=1 + len(config["runs"])) as pool:
        jobs = [pool.submit(wait_baseline)] if baseline is not None else []
        jobs.extend(pool.submit(train_job, config, job, output) for job in config["runs"])
        failures = []
        for future in as_completed(jobs):
            if future.exception():
                print(f"Training job failed: {future.exception()}", flush=True)
                failures.append(future.exception())
            else:
                yield future.result()
        if failures:
            raise RuntimeError("Some training jobs failed.") from failures[0]


def run_queue(config):
    baseline = ROOT / config["wait_for"] if config.get("wait_for") else None
    source = ROOT / config["initial_checkpoint"]
    if not source.is_file():
        raise FileNotFoundError(source)
    output = ROOT / config["output"]
    # An exclusive directory also prevents a second launcher starting duplicate GPU jobs.
    output.mkdir(parents=True)
    (output / "queue.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    runs = ready_runs(config, baseline, output)
    if config.get("defer_benchmarks"):
        runs = list(runs)  # Release training memory before starting independent evaluations.
    with ThreadPoolExecutor(max_workers=1) as cpu:
        checks = [cpu.submit(benchmark, config, run, output) for run in runs]
        for result in checks:
            result.result()
    print("Training and benchmarks finished.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_queue.yaml")
    run_queue(read(parser.parse_args().config))
