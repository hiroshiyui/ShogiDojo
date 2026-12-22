#!/usr/bin/env python3
"""Upgrade packed shards to format version 2 without replaying games.

Version 2 corrects the results of games that were wrongly labelled as
draws, and adds the engines' evaluations and the player ratings. All of
that is in the text of the CSA files, so this takes a small fraction of
the time of ``preprocess_kifu.py``. The input dataset is not modified,
and re-running the same command resumes an interrupted run.

Usage (the CSA files must be extracted, see Bonanza_Reference.md):
    python scripts/bonanza/upgrade_packed.py \\
        --input data/packed/wdoor_all --output data/packed/wdoor_all_v2 \\
        --workers 8

If the CSA files are no longer where they were during preprocessing, say
data/wdoor/2025/x.csa is now at /mnt/kifu/2025/x.csa, add:
        --strip-prefix data/wdoor --csa-dir /mnt/kifu
"""

from __future__ import annotations

import argparse
import logging
import os
import time

from shogi_dojo.bonanza.packed import upgrade_packed_dataset

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="Version 1 packed dataset.")
    parser.add_argument("--output", required=True, help="Directory for the version 2 dataset.")
    parser.add_argument("--csa-dir", help="Directory that now holds the CSA files.")
    parser.add_argument("--strip-prefix", default="",
                        help="Prefix to remove from the recorded paths before "
                             "looking them up in --csa-dir.")
    parser.add_argument("--shards", type=int, nargs="+",
                        help="Convert only these shard numbers (default: all).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="Parallel worker processes (default: CPU count - 2).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    t0 = time.time()

    def progress(result: dict) -> None:
        logger.info("shard %05d: %d samples%s", result["shard_id"], result["num_samples"],
                    "  (replayed)" if result["replayed"] else "")

    count = upgrade_packed_dataset(
        args.input, args.output, csa_dir=args.csa_dir, strip_prefix=args.strip_prefix,
        shard_ids=args.shards, num_workers=args.workers, progress=progress,
    )
    logger.info("Upgraded %d shard(s) in %.1f min.", count, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
