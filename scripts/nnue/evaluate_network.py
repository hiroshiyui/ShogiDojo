#!/usr/bin/env python3
"""Measure an nn.bin on validation positions.

Works for our networks and for other engines' networks of the same shape, so
it shows how far training still is from, for example, Suisho5 itself.

    python scripts/nnue/evaluate_network.py nnue_runs/kp256/best/nn.bin
    python scripts/nnue/evaluate_network.py /path/to/suisho5/nn.bin --fv-scale 24

Lower is better. Only a match shows playing strength.
"""

import argparse

import torch

from shogi_dojo.nnue.data import PackedSfenReader
from shogi_dojo.nnue.model import FV_SCALE
from shogi_dojo.nnue.nnue_file import read_nnue, to_model
from shogi_dojo.nnue.paths import resolve_data_path
from shogi_dojo.nnue.trainer import validate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure an nn.bin on validation positions")
    parser.add_argument("network", help="nn.bin; relative to $SHOGIDOJO_DATA_DIR.")
    parser.add_argument("--data", default="shogi_suisho5_depth9/shuffled.bin")
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--fv-scale", type=int, default=FV_SCALE,
                        help="The network's FV_SCALE (ours: 16, Suisho5: 24).")
    parser.add_argument("--score-scale", type=float, default=600.0)
    parser.add_argument("--result-weight", type=float, default=0.2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    model = to_model(read_nnue(resolve_data_path(args.network))).to(args.device)
    with torch.no_grad():  # a larger FV_SCALE means smaller scores
        model.output.weight *= FV_SCALE / args.fv_scale
        model.output.bias *= FV_SCALE / args.fv_scale
    reader = PackedSfenReader(args.data, args.batch_size, count=args.count)
    result = validate(model, reader, args.device, args.result_weight, args.score_scale)
    print(f"{args.network} ({model.feature_set}), {reader.num_batches * args.batch_size:,} positions")
    for name, value in result.items():
        print(f"  {name:<12} {value:.6f}")


if __name__ == "__main__":
    main()
