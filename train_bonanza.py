#!/usr/bin/env python3
"""Entry point for Bonanza-method supervised training.

Usage:
    # Train on a small set of CSA files passed directly on the command line:
    python train_bonanza.py --data games.csa other.csa

    # For large datasets (e.g. the shogi-server wdoor archives contain
    # ~167K files which would use ~200 GB loaded into RAM), use both
    # --data-list (to avoid the argv limit) and --streaming (to avoid
    # OOM):
    find data/wdoor -name '*.csa' > data/wdoor_files.txt
    python train_bonanza.py --data-list data/wdoor_files.txt \
        --streaming --min-ply 10

    # Skip the first 10 plies (opening book moves) and use the default config:
    python train_bonanza.py --config configs/bonanza/default.yaml \
        --data-list data/wdoor_files.txt --streaming --min-ply 10

    # Resume training from a saved checkpoint (epoch- or step-based):
    python train_bonanza.py --resume checkpoints/bonanza_epoch_0010.pt \
        --data-list data/wdoor_files.txt --streaming

    # Fastest: preprocess the CSA files once, then train from the packed
    # shards (no CSA parsing or legal-move generation during training):
    python scripts/bonanza/preprocess_kifu.py \
        --data-list data/wdoor_files.txt --output data/packed/wdoor \
        --min-ply 10 --workers 10
    python train_bonanza.py --config configs/bonanza/default.yaml \
        --packed data/packed/wdoor

    # v2 recipe: bigger net, AMP, cosine LR, and 2% of shards (whole
    # games) held out for validation; the best model is saved as
    # checkpoints/bonanza_v2/bonanza_best.pt:
    python train_bonanza.py --config configs/bonanza/v2.yaml \
        --packed data/packed/wdoor_all --val-fraction 0.02

    # Add newer games from a second folder. Validation games come from the
    # first folder only, so the accuracy stays comparable:
    python train_bonanza.py --config configs/bonanza/v3.yaml \
        --packed data/packed/wdoor_all_v2 data/packed/wdoor_2026b \
        --val-fraction 0.02

    # Fine-tuning: continue from a trained network on newer games:
    python train_bonanza.py --config configs/bonanza/v3_finetune.yaml \
        --init-from checkpoints/bonanza_v3/bonanza_best_weights.pt \
        --packed data/packed/wdoor_2026b --val-fraction 0.04

Before running, you need Shogi game records in CSA format.
See doc/bonanza/Bonanza_Reference.md §5 for data sources.
"""

import argparse
import logging
from pathlib import Path

import yaml

from shogi_dojo.bonanza.dataset import (
    StreamingSupervisedDataset,
    SupervisedDataset,
)
from shogi_dojo.bonanza.packed import PackedDataset, open_packed
from shogi_dojo.bonanza.trainer import BonanzaTrainer


def _read_data_list(path: str) -> list[str]:
    """Read a newline-separated list of CSA file paths."""
    lines = Path(path).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def main():
    parser = argparse.ArgumentParser(description="ShogiDojo Bonanza Trainer")
    parser.add_argument(
        "--config", type=str, default="configs/bonanza/tiny.yaml",
        help="Path to training config YAML (default: configs/bonanza/tiny.yaml)",
    )
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--data", type=str, nargs="+",
        help="One or more CSA game record files. Use for small datasets; "
             "for large datasets (thousands of files) prefer --data-list.",
    )
    data_group.add_argument(
        "--data-list", type=str,
        help="Path to a text file listing one CSA file path per line. "
             "Use this for large datasets (e.g. ~167K files from the "
             "shogi-server wdoor archives) to avoid the argv limit. "
             "Build with: find data/wdoor -name '*.csa' > data/wdoor_files.txt",
    )
    data_group.add_argument(
        "--packed", type=str, nargs="+",
        help="One or more directories of pre-processed shards written by "
             "scripts/bonanza/preprocess_kifu.py. With several, put the "
             "main dataset first: --val-fraction holds out games from the "
             "first one only. Much faster than "
             "--streaming because the CSA replay and legal-move "
             "generation were done once up front. --min-ply/--max-ply "
             "are ignored (they were applied at preprocessing time).",
    )
    parser.add_argument(
        "--min-ply", type=int, default=1,
        help="Skip positions before this ply number (default: 1 = include all).",
    )
    parser.add_argument(
        "--max-ply", type=int, default=512,
        help="Stop replaying after this ply (default: 512).",
    )
    parser.add_argument(
        "--streaming", action="store_true",
        help="Use StreamingSupervisedDataset (bounded memory, recommended "
             "for the full 167K-file wdoor dataset). Default uses the "
             "map-style SupervisedDataset which loads everything into RAM.",
    )
    parser.add_argument(
        "--buffer-size", type=int, default=10000,
        help="Shuffle buffer size for streaming mode (default: 10000).",
    )
    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument(
        "--init-from", type=str, default=None,
        help="Fine-tuning: start a new run from the weights in this "
             "checkpoint instead of random ones. Unlike --resume, the "
             "optimizer, learning rate and epochs start fresh, so data and "
             "config may differ. See configs/bonanza/v3_finetune.yaml.",
    )
    start_group.add_argument(
        "--resume", type=str, default=None,
        help="Path to a checkpoint file (.pt) to resume training from. "
             "An epoch checkpoint continues at the next epoch. A step "
             "checkpoint continues in the middle of its epoch; pass the "
             "same data and --val-fraction/--val-seed as before. With "
             "--streaming, the rest of that epoch is skipped instead.",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=None,
        help="With --packed: hold out this fraction of shards (whole games) "
             "for validation, e.g. 0.02. Validation runs after every epoch "
             "and the best model is saved as bonanza_best.pt.",
    )
    parser.add_argument(
        "--val-seed", type=int, default=0,
        help="Seed for choosing the validation shards (default: 0). Keep it "
             "fixed when resuming so the split does not change.",
    )
    parser.add_argument(
        "--min-rating", type=int, default=None,
        help="With --packed: train only on games where both players are "
             "rated at least this much, e.g. 3000; unrated games are left "
             "out. Validation still uses every held-out game, so accuracy "
             "stays comparable with unfiltered runs. Keep it fixed when "
             "resuming.",
    )
    args = parser.parse_args()
    if args.val_fraction is not None and not args.packed:
        parser.error("--val-fraction requires --packed.")
    if args.min_rating is not None and not args.packed:
        parser.error("--min-rating requires --packed.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.data_list:
        data_files = _read_data_list(args.data_list)
        logging.info("Loaded %d CSA file path(s) from %s", len(data_files), args.data_list)
    else:
        data_files = args.data

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    val_dataset = None

    if args.packed:
        for folder in args.packed:
            info = PackedDataset(folder)
            logging.info(
                "Dataset: %d packed samples in %d shard(s) from %s "
                "(min_ply=%d, max_ply=%d at preprocessing time).",
                len(info), info.num_shards, folder,
                info.config["min_ply"], info.config["max_ply"],
            )
        dataset, val_dataset = open_packed(
            args.packed, args.val_fraction, args.val_seed, args.min_rating,
        )
        if val_dataset is not None:
            logging.info(
                "Validation split: %d shard(s) / %d samples held out from %s (seed=%d).",
                val_dataset.num_shards, len(val_dataset), args.packed[0], args.val_seed,
            )
        logging.info(
            "Training on %d samples in %d shard(s)%s.",
            len(dataset), dataset.num_shards,
            "" if args.min_rating is None
            else f", only games with both players rated >= {args.min_rating}",
        )
    elif args.streaming:
        dataset = StreamingSupervisedDataset(
            csa_files=data_files,
            min_ply=args.min_ply,
            max_ply=args.max_ply,
            buffer_size=args.buffer_size,
        )
        logging.info(
            "Dataset: streaming over %d file(s), buffer_size=%d.",
            len(data_files), args.buffer_size,
        )
    else:
        dataset = SupervisedDataset.from_csa_files(
            data_files,
            min_ply=args.min_ply,
            max_ply=args.max_ply,
        )
        logging.info(
            "Dataset: %d training samples from %d file(s).",
            len(dataset), len(data_files),
        )

    trainer = BonanzaTrainer(cfg)
    if args.init_from:
        trainer.init_from(args.init_from)
    if args.resume:
        trainer.resume_from(args.resume)
    trainer.train(dataset, val_dataset=val_dataset)


if __name__ == "__main__":
    main()
