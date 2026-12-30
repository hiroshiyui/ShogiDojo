"""Random positions and packed records shared by the NNUE tests."""

import random

import numpy as np
import shogi

from shogi_dojo.nnue.packed_sfen import RECORD_DTYPE, pack_sfen, position_from_board


def random_boards(count: int, seed: int = 0) -> list[shogi.Board]:
    """Positions from random games; long ones have drops and promotions."""
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = shogi.Board()
        for _ in range(rng.randrange(0, 150)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    return boards


def make_records(boards: list[shogi.Board], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    records = np.zeros(len(boards), RECORD_DTYPE)
    for record, board in zip(records, boards):
        record["sfen"] = np.frombuffer(pack_sfen(position_from_board(board)), np.uint8)
        record["score"] = rng.integers(-2000, 2000)
        record["result"] = rng.choice([-1, 1])
    return records
