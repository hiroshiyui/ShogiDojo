#!/usr/bin/env python3
"""Write tests/legal_moves.txt: random positions and their legal moves.

The moves come from python-shogi, an independent program, so a mistake in our
move generator cannot hide. Needs `pip install python-shogi`.

    python tools/make_legal_moves.py > tests/legal_moves.txt

One line per position: SFEN | number of moves | checksum of the sorted moves.
"""

import random

import shogi


def checksum(moves):
    """The 64-bit FNV-1a hash of the sorted moves, joined by spaces."""
    value = 0xCBF29CE484222325
    for byte in " ".join(sorted(moves)).encode():
        value = (value ^ byte) * 0x100000001B3 % 2**64
    return value


def main():
    rng = random.Random(1)
    lines = []
    while len(lines) < 3000:
        board = shogi.Board()
        for _ in range(rng.randrange(1, 300)):
            moves = list(board.legal_moves)
            if not moves:
                break
            # Prefer checks and captures, which lead to unusual positions.
            sample = rng.sample(moves, min(4, len(moves)))
            forcing = [m for m in sample if board.piece_at(m.to_square)]
            board.push(rng.choice(forcing or sample))
            if rng.random() < 0.04:
                usi = [m.usi() for m in board.legal_moves]
                lines.append(f"{board.sfen()}|{len(usi)}|{checksum(usi):016x}")
    print("\n".join(lines[:3000]))


main()
