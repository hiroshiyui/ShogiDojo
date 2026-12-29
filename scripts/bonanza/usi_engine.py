#!/usr/bin/env python3
"""Offer a trained network as a USI engine, for Shogi apps such as ShogiHome.

Apps want a single program without arguments, so register a small start
script instead of this file. ``shogidojo-v3.sh`` is ready to use for v3; copy
it for other networks. See doc/bonanza/Network_and_Search.md, section 6.

You can also try it by hand; type ``usi``, ``isready``,
``position startpos``, ``go nodes 100`` and ``quit``.

Strength depends on ``--simulations`` (also an option inside the app). If
the app sends a clock, the engine stops early enough to stay within it.
"""

import argparse
import logging
import sys

import torch

from match import _fpu_value, _load_network

from shogi_dojo.bonanza.evaluation import DEFAULT_FPU_REDUCTION
from shogi_dojo.bonanza.rules import make_evaluate_fn
from shogi_dojo.bonanza.usi import UsiServer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="USI engine for a trained network")
    parser.add_argument("--checkpoint", required=True, help="Network checkpoint (.pt).")
    parser.add_argument("--simulations", type=int, default=800,
                        help="Most MCTS simulations per move. Default 800.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 (default) always plays the best move; larger values "
                             "add variety.")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--fpu-reduction", type=_fpu_value, default=DEFAULT_FPU_REDUCTION)
    parser.add_argument("--device", default="cpu",
                        help="cpu (default), cuda, or auto (cuda if there is one).")
    parser.add_argument("--name", default="ShogiDojo", help="Name shown in the app.")
    args = parser.parse_args(argv)

    # Standard output belongs to the protocol, so log to standard error.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info("Using device %s.", device)

    server = UsiServer(
        make_evaluate=lambda: make_evaluate_fn(_load_network(args.checkpoint), device),
        # Without flush=True, answers would wait in a buffer and the app
        # would think the engine is dead.
        write=lambda line: print(line, flush=True),
        simulations=args.simulations,
        temperature=args.temperature,
        c_puct=args.c_puct,
        fpu_reduction=args.fpu_reduction,
        name=args.name,
    )
    server.run(sys.stdin)


if __name__ == "__main__":
    main()
