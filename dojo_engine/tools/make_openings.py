#!/usr/bin/env python3
"""Write openings.txt: balanced positions from real games, to start matches.

An engine plays the same moves every time from the same position, so a match
needs many different ones. We take the position after 24 moves of Floodgate
games between strong players, where the engine that played there thought that
neither side was better by more than about a pawn.

Run in the ShogiDojo repository, with its Python environment:

    python dojo_engine/tools/make_openings.py data/wdoor/2026 \
        > dojo_engine/tools/openings.txt
"""

import random
import sys
from pathlib import Path

import shogi
import shogi.CSA

from shogi_dojo.bonanza.annotations import MISSING, parse_annotations

COUNT = 1000
PLY = 24
MIN_RATING = 3500
MAX_ADVANTAGE = 100


def opening(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    notes = parse_annotations(text)
    if min(notes.black_rate, notes.white_rate) < MIN_RATING:
        return None
    nearby = [e for e in notes.evals[PLY - 1 : PLY + 2] if e != MISSING]
    if len(nearby) < 2 or max(map(abs, nearby)) > MAX_ADVANTAGE:
        return None
    game = shogi.CSA.Parser.parse_str(text)[0]
    board = shogi.Board(game["sfen"])
    if len(game["moves"]) < 2 * PLY or board.sfen() != shogi.Board().sfen():
        return None
    for move in game["moves"][:PLY]:
        board.push_usi(move)
    return None if board.is_check() else board.sfen()


def main():
    paths = sorted(Path(sys.argv[1]).rglob("*.csa"))
    random.Random(1).shuffle(paths)
    found = {}  # keyed by the position without its move number
    for path in paths:
        try:
            sfen = opening(path)
        except (ValueError, KeyError, IndexError):
            continue  # a damaged or unfinished record
        if sfen:
            found.setdefault(sfen.rsplit(" ", 1)[0], sfen)
        if len(found) == COUNT:
            break
    print("\n".join(found.values()))


if __name__ == "__main__":
    main()
