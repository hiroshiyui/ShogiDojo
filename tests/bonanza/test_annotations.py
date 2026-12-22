"""Tests for floodgate annotations and the version 1 → 2 shard upgrade.

Coverage goals:
  - parse_annotations: result from the 'summary line and from every kind of
    % line, evaluation sign / alignment / clipping, book-move zeros, ratings,
    files without any annotation.
  - replay_game and PackedDataset deliver them for the right position.
  - upgrade_packed_dataset gives exactly what a full rebuild gives, leaves
    its input alone, resumes, and never mislabels when files do not match.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch

from shogi_dojo.bonanza import packed as packed_module
from shogi_dojo.bonanza.annotations import EVAL_LIMIT, MISSING, parse_annotations
from shogi_dojo.bonanza.dataset import parse_csa_string, replay_game
from shogi_dojo.bonanza.packed import (
    PackedDataset,
    preprocess_csa_files,
    upgrade_packed_dataset,
)
from shogi_dojo.bonanza.trainer import BonanzaTrainer
from tests.bonanza.test_packed import _START, GAME_SHORT, GAME_UNFINISHED, _tiny_config

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "scripts", "bonanza"))

from upgrade_packed import main as upgrade_main  # noqa: E402

ANNOTATED = _START + """\
'black_rate:TestBlack+abc:3503.6
'white_rate:TestWhite+def:2100.0
+7776FU
T1
'** 120 -3334FU +2726FU
-3334FU
T1
'** 80 +2726FU
+2726FU
T1
'** 0
-8384FU
T1
%TORYO
'summary:toryo:TestBlack lose:TestWhite win
"""

# Black declares a win; python-shogi alone calls this a draw.
KACHI = _START + "+7776FU\n-3334FU\n%KACHI\n"


class TestWinner:
    @pytest.mark.parametrize("ending, winner", [
        ("%TORYO", "w"), ("%TIME_UP", "w"), ("%ILLEGAL_MOVE", "w"),   # Black to move
        ("%KACHI", "b"),
        ("%+ILLEGAL_ACTION", "w"), ("%-ILLEGAL_ACTION", "b"),
        ("%SENNICHITE", None), ("%CHUDAN", None), ("", None),
    ])
    def test_from_special_move(self, ending, winner):
        assert parse_annotations(_START + f"+7776FU\n-3334FU\n{ending}\n").winner == winner

    def test_white_to_move(self):
        assert parse_annotations(_START + "+7776FU\n%TORYO\n").winner == "b"
        assert parse_annotations(_START + "+7776FU\n%KACHI\n").winner == "w"

    @pytest.mark.parametrize("summary, winner", [
        ("time up:TestBlack win:TestWhite lose", "b"),
        ("illegal kachi:TestBlack lose:TestWhite win", "w"),
        ("max_moves:TestBlack draw:TestWhite draw", None),
        ("toryo:odd:name win win:other name lose", "b"),
    ])
    def test_summary_line_wins_over_special_move(self, summary, winner):
        # %KACHI by Black would give "b"; the server's verdict decides.
        text = _START + f"+7776FU\n-3334FU\n%KACHI\n'summary:{summary}\n"
        assert parse_annotations(text).winner == winner

    def test_parse_csa_string_uses_it(self):
        assert parse_csa_string(KACHI)[0]["winner"] == "b"


class TestEvalsAndRatings:
    def test_evals_are_from_the_movers_side(self):
        # +80 is good for Black, so it is -80 for White, who moved. The
        # bare 0 (book move) and the absent comment are both "missing".
        notes = parse_annotations(ANNOTATED)
        assert notes.evals == [120, -80, MISSING, MISSING]
        assert notes.num_moves == 4

    def test_ratings(self):
        notes = parse_annotations(ANNOTATED)
        assert (notes.black_rate, notes.white_rate) == (3504, 2100)

    @pytest.mark.parametrize("comment, expected", [
        ("'** 0 -3334FU", 0),
        ("'** 99999999 -3334FU", EVAL_LIMIT),
        ("'** -2147483647", -EVAL_LIMIT),
        ("'** Joseki", MISSING),
        ("'** 50 -3334FU\n'** 70 -3334FU", 50),
    ])
    def test_unusual_comments(self, comment, expected):
        assert parse_annotations(_START + f"+7776FU\n{comment}\n").evals == [expected]

    def test_plain_file_has_no_annotations(self):
        notes = parse_annotations(GAME_SHORT)
        assert notes.evals == [MISSING] * 3
        assert notes.black_rate == notes.white_rate == MISSING

    def test_replay_game_attaches_them_to_the_position_before_the_move(self):
        samples = replay_game(parse_csa_string(ANNOTATED)[0], min_ply=2)
        assert [s["eval"] for s in samples] == [-80, MISSING, MISSING]
        assert [s["rating_own"] for s in samples] == [2100, 3504, 2100]
        assert [s["rating_opp"] for s in samples] == [3504, 2100, 3504]
        assert [s["value_target"] for s in samples] == [1.0, -1.0, 1.0]


GAMES = [ANNOTATED, KACHI, GAME_SHORT, _START, GAME_UNFINISHED]   # _START has no moves


@pytest.fixture
def files(tmp_path):
    csa = tmp_path / "csa"
    csa.mkdir()
    paths = []
    for i, text in enumerate(GAMES * 2):
        (csa / f"{i}.csa").write_text(text)
        paths.append(str(csa / f"{i}.csa"))
    return paths


def _make_v1(files, out, **kwargs):
    """Build a dataset as version 1 did: no annotations, KACHI = draw."""
    preprocess_csa_files(files, out, files_per_shard=5, **kwargs)
    config = json.loads((out / "config.json").read_text())
    config["format_version"] = 1
    (out / "config.json").write_text(json.dumps(config))
    for shard in out.glob("shard_*"):
        for name in ("eval", "rating_own", "rating_opp"):
            (shard / f"{name}.npy").unlink()
        value = np.load(shard / "value.npy")
        np.save(shard / "value.npy", np.zeros_like(value))
        meta = json.loads((shard / "meta.json").read_text())
        meta["format_version"] = 1
        (shard / "meta.json").write_text(json.dumps(meta))


def _assert_same_dataset(a, b):
    names = sorted(p.relative_to(a) for p in a.rglob("*.npy"))
    assert names == sorted(p.relative_to(b) for p in b.rglob("*.npy"))
    for name in names:
        x, y = np.load(a / name), np.load(b / name)
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y, err_msg=str(name))


class TestPackedDatasetVersions:
    def test_batches_contain_annotations(self, files, tmp_path):
        preprocess_csa_files(files, tmp_path / "v2")
        batch = PackedDataset(tmp_path / "v2").__getitems__([0, 1, 2])
        assert batch["eval"][:2].tolist() == [120.0, -80.0]
        assert torch.isnan(batch["eval"][2])
        assert batch["rating_own"].tolist() == [3504.0, 2100.0, 3504.0]

    def test_version_1_is_still_readable(self, files, tmp_path):
        _make_v1(files, tmp_path / "v1")
        ds = PackedDataset(tmp_path / "v1")
        assert not ds.has_annotations
        assert "eval" not in ds.__getitems__([0, 1])

    def test_trainer_accepts_annotated_batches(self, files, tmp_path):
        preprocess_csa_files(files, tmp_path / "v2")
        BonanzaTrainer(_tiny_config(str(tmp_path / "ck"))).train(PackedDataset(tmp_path / "v2"))


class TestUpgrade:
    @pytest.mark.parametrize("min_ply, workers", [(1, 1), (3, 1), (1, 2)])
    def test_identical_to_full_rebuild(self, files, tmp_path, min_ply, workers):
        # With min_ply=3 some games contribute no samples at all.
        _make_v1(files, tmp_path / "v1", min_ply=min_ply)
        preprocess_csa_files(files, tmp_path / "ref", files_per_shard=5, min_ply=min_ply)
        results = []
        n = upgrade_packed_dataset(
            tmp_path / "v1", tmp_path / "v2", num_workers=workers, progress=results.append,
        )
        assert n == 2
        assert not any(r["replayed"] for r in results)
        _assert_same_dataset(tmp_path / "v2", tmp_path / "ref")

    def test_input_is_untouched_and_arrays_are_shared(self, files, tmp_path):
        _make_v1(files, tmp_path / "v1")
        upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v2")
        assert not np.load(tmp_path / "v1/shard_00000/value.npy").any()
        assert np.load(tmp_path / "v2/shard_00000/value.npy").any()
        assert os.path.samefile(
            tmp_path / "v1/shard_00000/planes.npy", tmp_path / "v2/shard_00000/planes.npy",
        )

    def test_resumes(self, files, tmp_path):
        _make_v1(files, tmp_path / "v1")
        assert upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v2", shard_ids=[1]) == 1
        assert upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v2") == 1
        assert upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v2") == 0

    def test_replays_when_a_game_was_cut_short(self, files, tmp_path):
        # A pawn cannot move two squares, so replay stops there and the rows
        # no longer match the number of moves in the file.
        with open(files[0], "w") as f:
            f.write(_START + "+7776FU\n-3334FU\n+2725FU\n-8384FU\n")
        _make_v1(files, tmp_path / "v1")
        preprocess_csa_files(files, tmp_path / "ref", files_per_shard=5)
        results = []
        upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v2", progress=results.append)
        _assert_same_dataset(tmp_path / "v2", tmp_path / "ref")
        assert [r["replayed"] for r in results] == [True, False]

    def test_mismatched_lengths_are_never_relabelled(self):
        scalars = np.zeros((4, 17), dtype=np.float32)
        scalars[:, -1] = np.array([1, 2, 1, 2]) / 200      # two games of 2 plies
        three_and_one = [_START + "+7776FU\n-3334FU\n+2726FU\n", _START + "+7776FU\n"]
        assert packed_module._relabel(three_and_one, scalars, 2, 1, 512) is None
        two_and_two = [_START + "+7776FU\n-3334FU\n"] * 2
        assert packed_module._relabel(two_and_two, scalars, 2, 1, 512) is not None

    def test_missing_csa_file_is_an_error(self, files, tmp_path):
        _make_v1(files, tmp_path / "v1")
        os.unlink(files[2])
        with pytest.raises(FileNotFoundError):
            upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v2")

    def test_rejects_wrong_input(self, files, tmp_path):
        preprocess_csa_files(files, tmp_path / "v2")
        with pytest.raises(ValueError, match="version 1"):
            upgrade_packed_dataset(tmp_path / "v2", tmp_path / "x")
        _make_v1(files, tmp_path / "v1")
        with pytest.raises(ValueError, match="different directory"):
            upgrade_packed_dataset(tmp_path / "v1", tmp_path / "v1")

    def test_cli_with_moved_files(self, files, tmp_path):
        _make_v1(files, tmp_path / "v1")
        os.rename(tmp_path / "csa", tmp_path / "moved")
        upgrade_main([
            "--input", str(tmp_path / "v1"), "--output", str(tmp_path / "v2"),
            "--strip-prefix", str(tmp_path / "csa"), "--csa-dir", str(tmp_path / "moved"),
            "--workers", "1",
        ])
        assert PackedDataset(tmp_path / "v2").has_annotations
