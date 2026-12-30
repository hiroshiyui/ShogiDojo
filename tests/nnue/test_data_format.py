"""Record format, features, and the C++ decoder against the Python one."""

import numpy as np
import pytest
import shogi

from shogi_dojo.nnue.features import (
    INPUT_SIZE,
    NUM_BONA_PIECES,
    active_features,
    bona_pieces,
)
from shogi_dojo.nnue.native import decode_records
from shogi_dojo.nnue.packed_sfen import (
    RECORD_DTYPE,
    RECORD_SIZE,
    pack_sfen,
    position_from_board,
    square_from_python_shogi,
    unpack_sfen,
)

from .positions import make_records, random_boards

REAL_RECORD = (
    "7c8e110448bca405878d00a4c30facc403293c7e"
    "7d128c4861000e4932d6399f04fb00008300ff00"
)


def test_record_is_40_bytes():
    assert RECORD_DTYPE.itemsize == RECORD_SIZE == 40


def test_square_numbering():
    assert square_from_python_shogi(8) == 0     # 1a
    assert square_from_python_shogi(0) == 72    # 9a
    assert square_from_python_shogi(17) == 1    # 1b
    assert square_from_python_shogi(72) == 80   # 9i


def test_pack_and_unpack_random_positions():
    boards = random_boards(60)
    assert any(sum(b.pieces_in_hand[0].values()) for b in boards)
    for board in boards:
        position = position_from_board(board)
        assert unpack_sfen(pack_sfen(position)) == position


def test_unpack_a_real_record():
    """The first record of the Suisho5 dataset's validation file.

    Its bytes were not written by our own pack_sfen, so this catches a
    mistake that packing and unpacking would share.
    """
    data = bytes.fromhex(REAL_RECORD)
    position = unpack_sfen(data[:32])
    on_board = len(position.pieces)
    in_hand = sum(sum(hand.values()) for hand in position.hands)
    assert on_board + in_hand == 38
    assert pack_sfen(position) == data[:32]


def test_unpack_rejects_bad_data():
    with pytest.raises(ValueError):
        unpack_sfen(b"\0" * 31)
    with pytest.raises(ValueError):
        unpack_sfen(b"\0" * 32)  # both kings on one square


def test_start_position_looks_the_same_to_both_players():
    position = position_from_board(shogi.Board())
    black, white = bona_pieces(position, shogi.BLACK), bona_pieces(position, shogi.WHITE)
    assert black == white
    assert black[1:] == (44, 36)  # my king on 5i, the enemy king on 5a


def test_known_feature_numbers():
    # Black: king 5i, pawn on 7f, two pawns in hand. White: king 5a, a promoted pawn on 1c.
    position = position_from_board(shogi.Board("4k4/9/8+p/9/9/2P6/9/9/4K4 b 2P 1"))
    pieces, my_king, enemy_king = bona_pieces(position, shogi.BLACK)
    expected = [1, 2, 90 + 59, 738 + 81 + 2]
    assert [p for p in pieces if p] == expected
    assert (my_king, enemy_king) == (44, 36)
    assert len(pieces) == 38
    white = [p for p in bona_pieces(position, shogi.WHITE)[0] if p]
    assert white == [20, 21, 90 + 81 + (80 - 59), 738 + (80 - 2)]
    assert active_features(position, shogi.BLACK, "halfkp")[-1] == 44 * 1548 + expected[-1]
    assert active_features(position, shogi.BLACK, "kp")[-2:] == [1548 + 44, 1548 + 81 + 36]


def test_input_sizes():
    assert NUM_BONA_PIECES == 1548
    assert INPUT_SIZE == {"kp": 1710, "halfkp": 125388}


@pytest.mark.parametrize("threads", [1, 3])
def test_cpp_decoder_matches_python(threads):
    boards = random_boards(80, seed=1)
    records = make_records(boards)
    pieces, kings, scores, results = decode_records(records.view(np.uint8), threads)
    assert {b.turn for b in boards} == {0, 1}
    for i, board in enumerate(boards):
        position = position_from_board(board)
        for side in range(2):
            expected, king, _ = bona_pieces(position, board.turn ^ side)
            assert sorted(pieces[i, side].tolist()) == expected
            assert kings[i, side] == king
    np.testing.assert_array_equal(scores, records["score"])
    np.testing.assert_array_equal(results, records["result"])


def test_cpp_decoder_reports_broken_records():
    records = make_records(random_boards(5))
    records["sfen"][3] = 0
    with pytest.raises(ValueError, match="record 3"):
        decode_records(records.view(np.uint8), 2)
    with pytest.raises(ValueError, match="multiple of 40"):
        decode_records(np.zeros(41, np.uint8))
