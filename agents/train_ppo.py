"""Train, fine-tune or resume the local PPO policy."""
import argparse
from pathlib import Path

import tensorboard.compat

tensorboard.compat.notf = True

from agents.training import ROOT, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ppo_local_v2.yaml")
    parser.add_argument("--smoke", action="store_true", help="Check the pipeline on very short episodes.")
    parser.add_argument("--resume", type=Path, help="Resume an existing run, including optimizer and progress.")
    parser.add_argument("--run-name", help="Directory name for a new run.")
    parser.add_argument("--device", help="Override the device (cpu, cuda or auto).")
    parser.add_argument("--stop-after-stage", type=int, help="Pause after this stage.")
    parser.add_argument("--init-from", type=Path, help="Start a new run with saved weights.")
    parser.add_argument("--start-stage", type=int, default=1, help="First stage of an initialized run.")
    args = parser.parse_args()
    train(args.config, smoke=args.smoke, resume=args.resume, run_name=args.run_name,
          device_override=args.device, stop_after_stage=args.stop_after_stage,
          initial_checkpoint=args.init_from, start_stage=args.start_stage)


if __name__ == "__main__":
    main()
