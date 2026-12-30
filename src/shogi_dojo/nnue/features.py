"""Input features: how a position is described to the network.

Every piece gets a number called **BonaPiece** (after the engine Bonanza)
that says *what* it is and *where*: "my pawn on 7f" is one number, "the
enemy's second pawn in hand" is another. There are 1,548 of them. A position
always has 38 such pieces (40 minus the two kings).

Everything is described **twice**, once from each player's point of view.
From White's view the board is turned by 180 degrees and "mine" / "the
enemy's" are swapped, so the network needs to learn each pattern only once.

Two feature sets, both supported by YaneuraOu:

- **K-P** (``kp``): the 38 piece numbers plus both king squares.
  1,710 inputs, so the network file is about 1 MB.
- **HalfKP** (``halfkp``): each piece number *combined with my king's
  square*. 81 x 1,548 = 125,388 inputs, about 64 MB. The network can learn
  that a gold is worth more next to the king.

Note: promoted pawns, lances, knights and silvers move like a gold, and
count as a gold here.

This module is the readable version; ``_decoder.cpp`` does the same work
during training.
"""

from __future__ import annotations

import shogi

from .packed_sfen import Position

NUM_SQUARES = 81
NUM_PIECES = 38
# First number for each piece in hand: (mine, the enemy's). The second pawn
# in hand is the next number, and so on; two pawns set both numbers.
HAND_BASE = {
    shogi.PAWN: (1, 20),
    shogi.LANCE: (39, 44),
    shogi.KNIGHT: (49, 54),
    shogi.SILVER: (59, 64),
    shogi.GOLD: (69, 74),
    shogi.BISHOP: (79, 82),
    shogi.ROOK: (85, 88),
}
_HAND_END = 90
# Pieces on the board: 81 numbers for mine, then 81 for the enemy's.
_BOARD_ORDER = (shogi.PAWN, shogi.LANCE, shogi.KNIGHT, shogi.SILVER, shogi.GOLD,
                shogi.BISHOP, shogi.PROM_BISHOP, shogi.ROOK, shogi.PROM_ROOK)
BOARD_BASE = {piece: (_HAND_END + 162 * i, _HAND_END + 162 * i + 81)
              for i, piece in enumerate(_BOARD_ORDER)}
for _piece in (shogi.PROM_PAWN, shogi.PROM_LANCE, shogi.PROM_KNIGHT, shogi.PROM_SILVER):
    BOARD_BASE[_piece] = BOARD_BASE[shogi.GOLD]

NUM_BONA_PIECES = _HAND_END + 162 * len(_BOARD_ORDER)  # 1,548

# Number of network inputs for each feature set.
INPUT_SIZE = {
    "kp": NUM_BONA_PIECES + 2 * NUM_SQUARES,  # 1,710
    "halfkp": NUM_SQUARES * NUM_BONA_PIECES,  # 125,388
}


def bona_pieces(position: Position, view: int) -> tuple[list[int], int, int]:
    """Describe a position from one player's view.

    Returns the 38 piece numbers (sorted), my king's square and the enemy
    king's square. A piece missing from the game counts as number 0.
    """
    def square(sq: int) -> int:
        return sq if view == shogi.BLACK else 80 - sq

    numbers = []
    for sq, (piece, color) in position.pieces.items():
        numbers.append(BOARD_BASE[piece][color != view] + square(sq))
    for color in (shogi.BLACK, shogi.WHITE):
        for piece, count in position.hands[color].items():
            numbers.extend(HAND_BASE[piece][color != view] + i for i in range(count))
    numbers += [0] * (NUM_PIECES - len(numbers))
    return sorted(numbers), square(position.kings[view]), square(position.kings[1 - view])


def active_features(position: Position, view: int, feature_set: str) -> list[int]:
    """The network inputs that are 1; all others are 0."""
    pieces, my_king, enemy_king = bona_pieces(position, view)
    if feature_set == "halfkp":
        return [my_king * NUM_BONA_PIECES + p for p in pieces]
    if feature_set == "kp":
        return pieces + [NUM_BONA_PIECES + my_king,
                         NUM_BONA_PIECES + NUM_SQUARES + enemy_king]
    raise ValueError(f"unknown feature set {feature_set!r}")
