"""The trained network at the repository root, ``nnue_kp256.nnue``.

The engine has the same test in ``dojo_engine/tests/nnue.rs``. If only one of
the two fails, Python and Rust no longer calculate the same. If both fail, the
file changed: after replacing it on purpose, update the scores in both tests.
"""

from pathlib import Path

import numpy as np
import pytest
import shogi

from shogi_dojo.nnue.model import FV_SCALE
from shogi_dojo.nnue.native import decode_records
from shogi_dojo.nnue.nnue_file import read_nnue

from .positions import make_records

NETWORK = Path(__file__).parents[2] / "nnue_kp256.nnue"


@pytest.mark.parametrize("sfen, score", [
    # The start, and two positions with pieces in hand from a real game.
    ("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1", 82),
    ("l+B4k1l/6gs1/p1sg+bpnpp/4p1p2/3p3r1/1pp1R4/PP1P1PP1P/1SG4P1/LN2KGSNL b N2p 61", -633),
    ("6+bkl/+B5gs1/p4p1pp/3sP4/3n2p2/1P3P3/P3+p1PLP/R1G4P1/L3KG1NL w R2SN5Pgn 132", 548),
])
def test_scores_of_known_positions(sfen, score):
    pieces, kings, _, _ = decode_records(make_records([shogi.Board(sfen)]).view(np.uint8))
    raw = int(read_nnue(NETWORK).evaluate_raw(pieces, kings)[0])
    # int() cuts off the decimals, as the engine's integer division does.
    assert int(raw / FV_SCALE) == score
