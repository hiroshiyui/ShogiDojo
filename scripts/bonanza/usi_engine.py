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
import importlib
import itertools
import logging
import os
import sys
import threading

# Only light imports here! PyTorch is loaded later, see _answer_first().
from shogi_dojo.bonanza.usi_identity import identity_lines


def _write(line: str) -> None:
    # Without flush=True, answers would wait in a buffer and the app would
    # think the engine is dead.
    print(line, flush=True)


def _answer_first(name: str, simulations: int) -> list[str]:
    """Answer ``usi`` at once, while PyTorch loads in the background.

    Returns the commands that arrived meanwhile and still need an answer.
    When the app only wants to know our name and options (it does so when the
    engine is registered), it sends ``quit`` next, and we never return.
    """
    pending: list[str] = []
    for line in iter(sys.stdin.readline, ""):
        command = line.split(" ", 1)[0].strip()
        if command == "usi":
            for answer in identity_lines(name, simulations):
                _write(answer)
            threading.Thread(
                target=importlib.import_module, args=("shogi_dojo.bonanza.usi",), daemon=True,
            ).start()
        elif command == "quit":
            os._exit(0)      # do not wait for the half-finished loading
        else:
            pending.append(line)
            if command != "setoption":
                break        # this one needs the real engine
    return pending


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="USI engine for a trained network")
    parser.add_argument("--checkpoint", required=True, help="Network checkpoint (.pt).")
    parser.add_argument("--simulations", type=int, default=800,
                        help="Most MCTS simulations per move. Default 800.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 (default) always plays the best move; larger values "
                             "add variety.")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Positions per network call. Above 1 the search is "
                             "much faster on a GPU. Default 1.")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--fpu-reduction", default=None,
                        help="First Play Urgency penalty, or 'none'. "
                             "Default: the same as in match.py.")
    parser.add_argument("--device", default="cpu",
                        help="cpu (default), cuda, or auto (cuda if there is one).")
    parser.add_argument("--name", default="ShogiDojo", help="Name shown in the app.")
    args = parser.parse_args(argv)

    # Standard output belongs to the protocol, so log to standard error.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    pending = _answer_first(args.name, args.simulations)

    import torch

    from match import _fpu_value, _load_network
    from shogi_dojo.bonanza.evaluation import DEFAULT_FPU_REDUCTION
    from shogi_dojo.bonanza.rules import make_evaluate_fn
    from shogi_dojo.bonanza.usi import UsiServer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info("Using device %s.", device)

    server = UsiServer(
        make_evaluate=lambda: make_evaluate_fn(_load_network(args.checkpoint), device),
        write=_write,
        simulations=args.simulations,
        temperature=args.temperature,
        c_puct=args.c_puct,
        fpu_reduction=(
            DEFAULT_FPU_REDUCTION if args.fpu_reduction is None
            else _fpu_value(args.fpu_reduction)
        ),
        name=args.name,
        batch_size=args.batch_size,
    )
    server.run(itertools.chain(pending, iter(sys.stdin.readline, "")))


if __name__ == "__main__":
    main()
