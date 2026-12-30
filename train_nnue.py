#!/usr/bin/env python3
"""Entry point for NNUE training.

The network learns to predict another engine's evaluations. The result is an
``nn.bin`` for the YaneuraOu engine. See doc/nnue/NNUE_Training.md.

Usage:
    # The folder that contains the datasets and receives the output:
    export SHOGIDOJO_DATA_DIR=/path/to/datasets

    # Short trial on the small validation file (a few minutes):
    python train_nnue.py --config configs/nnue/trial.yaml

    # The small K-P network:
    python train_nnue.py --config configs/nnue/kp256.yaml

    # Continue after an interruption:
    python train_nnue.py --config configs/nnue/kp256.yaml --resume
"""

import argparse
import logging

import yaml

from shogi_dojo.nnue.trainer import NnueTrainer, TrainingConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ShogiDojo NNUE trainer")
    parser.add_argument("--config", required=True, help="Training config (YAML).")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from last.pt in the output folder.")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="Change one setting of the config; can be repeated.")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: automatic).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    with open(args.config) as file:
        settings = yaml.safe_load(file)
    for change in args.set:
        name, equals, value = change.partition("=")
        if not equals:
            parser.error(f"expected NAME=VALUE, got {change!r}")
        settings[name] = yaml.safe_load(value)

    trainer = NnueTrainer(TrainingConfig.from_dict(settings), args.device)
    checkpoint = trainer.output_dir / "last.pt"
    if args.resume:
        trainer.resume(checkpoint)
    elif checkpoint.exists():
        parser.error(f"{checkpoint} already exists: use --resume, or another output_dir")
    trainer.train()


if __name__ == "__main__":
    main()
