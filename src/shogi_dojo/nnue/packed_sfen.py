"""The training record: YaneuraOu's ``PackedSfenValue`` (40 bytes).

Large NNUE datasets, such as nodchip's "shogi_suisho5_depth9", are simply
millions of these records one after another, without a header:

    bytes  0-31  the position, squeezed into exactly 256 bits (see below)
    bytes 32-33  score: the engine's evaluation, side to move's view (int16)
    bytes 34-35  move:  the engine's best move (not used here)
    bytes 36-37  ply:   the move number in the game
    byte  38     result: +1 the side to move won the game, -1 lost, 0 draw
    byte  39     padding

How 256 bits can hold any Shogi position
----------------------------------------
In order: 1 bit for the side to move, 7 bits for each king's square, then
the other 79 squares, then the pieces in hand. Pieces use a *Huffman code*:
frequent things get short codes (an empty square is a single 0 bit, a pawn
4 bits), rare ones long codes (a rook is 8 bits). A captured piece leaves
an empty square (1 bit) and its hand code is 1 bit shorter than its board
code, so the total is always 256.

This module is the *readable* decoder, used in tests and for looking at
single positions. Training uses the C++ version (``_decoder.cpp``), which
is far faster; the tests check that both give the same answer.

Squares here are numbered YaneuraOu's way: down each file, starting from
file 1. So square 0 is 1a (１一), 1 is 1b (１二), 9 is 2a (２一), 80 is 9i.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shogi

RECORD_SIZE = 40

RECORD_DTYPE = np.dtype([
    ("sfen", np.uint8, 32),
    ("score", "<i2"),
    ("move", "<u2"),
    ("ply", "<u2"),
    ("result", np.int8),
    ("padding", np.uint8),
])

# Piece types, numbered as python-shogi does (shogi.PAWN = 1 ... ).
# code value, number of bits (read from the lowest bit up).
_BOARD_CODES = {
    shogi.PAWN: (0x01, 2),
    shogi.LANCE: (0x03, 4),
    shogi.KNIGHT: (0x0B, 4),
    shogi.SILVER: (0x07, 4),
    shogi.GOLD: (0x0F, 5),
    shogi.BISHOP: (0x1F, 6),
    shogi.ROOK: (0x3F, 6),
}
_BOARD_LOOKUP = {code_bits: piece for piece, code_bits in _BOARD_CODES.items()}
# In hand the first bit ("not empty") is not needed, so it is dropped.
_HAND_LOOKUP = {(code >> 1, bits - 1): piece
                for piece, (code, bits) in _BOARD_CODES.items()}
# The order in which pieces in hand are written.
_HAND_ORDER = (shogi.PAWN, shogi.LANCE, shogi.KNIGHT, shogi.SILVER,
               shogi.GOLD, shogi.BISHOP, shogi.ROOK)


@dataclass
class Position:
    """A decoded position. Colors are ``shogi.BLACK`` (0) / ``shogi.WHITE`` (1)."""

    turn: int
    kings: tuple[int, int]
    # square -> (piece type, color), kings not included
    pieces: dict[int, tuple[int, int]] = field(default_factory=dict)
    # hands[color][piece type] = count (only pieces actually held)
    hands: tuple[dict[int, int], dict[int, int]] = field(
        default_factory=lambda: ({}, {}))


def square_from_python_shogi(square: int) -> int:
    """python-shogi counts along ranks from 9a; YaneuraOu down files from 1a."""
    rank, column = divmod(square, 9)
    return (8 - column) * 9 + rank


def position_from_board(board: shogi.Board) -> Position:
    """Convert a python-shogi board."""
    kings = [0, 0]
    pieces = {}
    for square in shogi.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue
        here = square_from_python_shogi(square)
        if piece.piece_type == shogi.KING:
            kings[piece.color] = here
        else:
            pieces[here] = (piece.piece_type, piece.color)
    hands = tuple({p: n for p, n in board.pieces_in_hand[c].items() if n}
                  for c in (shogi.BLACK, shogi.WHITE))
    return Position(board.turn, tuple(kings), pieces, hands)


class _BitReader:
    def __init__(self, data: bytes):
        self.value = int.from_bytes(data, "little")
        self.cursor = 0

    def read(self, count: int) -> int:
        result = (self.value >> self.cursor) & ((1 << count) - 1)
        self.cursor += count
        return result

    def read_code(self, lookup: dict[tuple[int, int], int]) -> int:
        """Read bits until they form a known piece code."""
        code = 0
        for bits in range(1, 7):
            code |= self.read(1) << (bits - 1)
            if (code, bits) in lookup:
                return lookup[code, bits]
        raise ValueError("invalid piece code in packed position")


def unpack_sfen(data: bytes) -> Position:
    """Decode the 32-byte position."""
    if len(data) != 32:
        raise ValueError(f"a packed position has 32 bytes, got {len(data)}")
    reader = _BitReader(bytes(data))
    turn = reader.read(1)
    kings = (reader.read(7), reader.read(7))
    if max(kings) > 80 or kings[0] == kings[1]:
        raise ValueError(f"invalid king squares {kings}")
    position = Position(turn, kings)
    for square in range(81):
        if square in kings:
            continue
        if reader.read(1) == 0:  # an empty square
            continue
        reader.cursor -= 1
        piece = reader.read_code(_BOARD_LOOKUP)
        # Gold cannot promote, so it has no promotion bit.
        promoted = reader.read(1) if piece != shogi.GOLD else 0
        color = reader.read(1)
        if promoted:
            piece = shogi.PIECE_PROMOTED[piece]
        position.pieces[square] = (piece, color)
    while reader.cursor < 256:
        piece = reader.read_code(_HAND_LOOKUP)
        promoted = reader.read(1) if piece != shogi.GOLD else 0
        color = reader.read(1)
        # "Promoted" in hand marks a piece missing from the game (handicap).
        if not promoted:
            hand = position.hands[color]
            hand[piece] = hand.get(piece, 0) + 1
    if reader.cursor != 256:
        raise ValueError("packed position does not end at bit 256")
    return position


def pack_sfen(position: Position) -> bytes:
    """Encode a position with all 40 pieces (used to make test data)."""
    value, cursor = 0, 0

    def write(bits: int, count: int) -> None:
        nonlocal value, cursor
        value |= bits << cursor
        cursor += count

    write(position.turn, 1)
    for king in position.kings:
        write(king, 7)
    for square in range(81):
        if square in position.kings:
            continue
        if square not in position.pieces:
            write(0, 1)
            continue
        piece, color = position.pieces[square]
        promoted = piece > shogi.KING
        base = shogi.PIECE_PROMOTED.index(piece) if promoted else piece
        write(*_BOARD_CODES[base])
        if base != shogi.GOLD:
            write(int(promoted), 1)
        write(color, 1)
    for color in (0, 1):
        for piece in _HAND_ORDER:
            code, bits = _BOARD_CODES[piece]
            for _ in range(position.hands[color].get(piece, 0)):
                write(code >> 1, bits - 1)
                if piece != shogi.GOLD:
                    write(0, 1)
                write(color, 1)
    if cursor != 256:
        raise ValueError(f"expected 256 bits, wrote {cursor}: are all 40 pieces there?")
    return value.to_bytes(32, "little")
