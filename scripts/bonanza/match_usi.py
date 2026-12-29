#!/usr/bin/env python3
"""Play a network against another Shogi engine and estimate its rating.

The other engine can be any program that speaks USI. If its rating is
known (floodgate lists many engines with fixed settings), the result gives
an estimate of our network's rating on the same scale:

    python scripts/bonanza/match_usi.py --device cuda --num-games 100 \
        --network checkpoints/bonanza_v3/bonanza_best_weights.pt \
        --engine /path/to/engine --engine-option Threads=1 \
        --go "depth 3" --engine-rating 2639

Floodgate ratings: https://wdoor.c.u-tokyo.ac.jp/shogi/x/players-floodgate.html

Tips:
- The engine must be set up like the rated one (same version, evaluation
  file and search limit), otherwise the rating does not apply to it.
- Choose an opponent that wins neither almost all nor almost no games;
  lopsided results say little. Repeat with opponents of different strength.
- Keep the temperature well above 0. Many engines always answer the same
  way, so without variety from our side the games would repeat.
"""

import argparse
import logging

import numpy as np

from match import _fpu_value, _load_network

from shogi_dojo.bonanza.evaluation import (
    DEFAULT_FPU_REDUCTION,
    NetworkPlayer,
    play_match,
)
from shogi_dojo.bonanza.usi import UsiEngine


def _option(text: str) -> tuple[str, str]:
    """Parse ``--engine-option NAME=VALUE``."""
    name, equals, value = text.partition("=")
    if not name or not equals:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name, value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Match between a network and a USI engine")
    parser.add_argument("--network", required=True, help="Network checkpoint (.pt).")
    parser.add_argument("--engine", required=True,
                        help="Command that starts the USI engine. It runs in the "
                             "engine's own folder.")
    parser.add_argument("--engine-option", type=_option, action="append", default=[],
                        metavar="NAME=VALUE", help="USI option; can be repeated.")
    parser.add_argument("--go", default="nodes 100000",
                        help="The engine's search limit per move, e.g. 'depth 3', "
                             "'nodes 1000000' or 'btime 0 wtime 0 byoyomi 1000'. "
                             "Default: 'nodes 100000'.")
    parser.add_argument("--engine-rating", type=float, default=None,
                        help="The engine's known rating, to estimate the network's.")
    parser.add_argument("--num-games", type=int, default=40,
                        help="Total games (rounded up to even). Default 40.")
    parser.add_argument("--num-simulations", type=int, default=200,
                        help="The network's MCTS simulations per move. Default 200.")
    parser.add_argument("--temperature", type=float, default=0.5,
                        help="The network's move sampling temperature. Default 0.5.")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--fpu-reduction", type=_fpu_value, default=DEFAULT_FPU_REDUCTION)
    parser.add_argument("--move-limit", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed. Give parallel runs different seeds.")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    network = NetworkPlayer(
        _load_network(args.network),
        num_simulations=args.num_simulations,
        temperature=args.temperature,
        c_puct=args.c_puct,
        fpu_reduction=args.fpu_reduction,
        move_limit=args.move_limit,
        device=args.device,
        rng=np.random.default_rng(args.seed),
    )
    with UsiEngine(args.engine, dict(args.engine_option), go=args.go) as engine:
        logging.info(
            "Match: network (%d simulations) against %s (go %s), %d games",
            args.num_simulations, engine.name, args.go, args.num_games,
        )
        result = play_match(network, engine, args.num_games, args.move_limit)
        engine_name = engine.name

    low, high = result.elo_interval
    print()
    print("=" * 60)
    print(f"Match result against {engine_name} (go {args.go}):")
    print(f"  Network wins:     {result.wins_a}")
    print(f"  Engine wins:      {result.wins_b}")
    print(f"  Draws:            {result.draws}")
    print(f"  Network's score:  {result.win_rate_a * 100:.1f}%")
    print(f"  Elo difference:   {result.elo_diff_a_minus_b:+.0f}  (95%: {low:+.0f} to {high:+.0f})")
    if args.engine_rating is not None:
        rating = args.engine_rating
        print(f"  Estimated rating: {rating + result.elo_diff_a_minus_b:.0f}  "
              f"(95%: {rating + low:.0f} to {rating + high:.0f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
