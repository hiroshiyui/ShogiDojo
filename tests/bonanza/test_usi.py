"""Tests for shogi_dojo.bonanza.usi and the two scripts built on it.

Coverage:
  - UsiEngine (app side), against a small fake engine: handshake, options,
    position and go commands, resigning, declaring a win, illegal moves,
    and clear errors for a crash, a time-out, a typo in an option name and
    a program that does not exist. The child process never survives.
  - UsiServer (engine side): protocol answers, legal moves, limits by nodes
    and by clock, stop / infinite, mate, repetition, bad input.
  - Helpers: parse_position, value_to_centipawns, thinking_time.
  - play_game: resignation and declaration decide the winner.
  - End to end: match_usi.py plays a real game against usi_engine.py.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest
import shogi

from shogi_dojo.bonanza.constants import BLACK, WHITE
from shogi_dojo.bonanza.evaluation import play_game, play_match
from shogi_dojo.bonanza.rules import legal_moves_fn
from shogi_dojo.bonanza.usi import (
    DECLARE_WIN,
    RESIGN,
    UsiEngine,
    UsiError,
    UsiServer,
    parse_position,
    thinking_time,
    value_to_centipawns,
)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SCRIPTS = os.path.join(_REPO_ROOT, "scripts", "bonanza")
sys.path.insert(0, _SCRIPTS)

import match_usi  # noqa: E402
from make_random_checkpoint import make_random_checkpoint  # noqa: E402

# Black is mated: a gold on 5h, protected by the pawn on 5g, attacks the king.
MATED = "4k4/9/9/9/9/9/4p4/4g4/4K4 b - 1"


# ---------------------------------------------------------------------------
# App side
# ---------------------------------------------------------------------------

# Writes down every command it receives and answers "go" as told.
_FAKE_ENGINE = """\
import sys, time
log, answer = sys.argv[1], sys.argv[2]
for line in sys.stdin:
    line = line.strip()
    with open(log, "a") as f:
        f.write(line + "\\n")
    if line == "usi":
        print("id name Fake Engine")
        print("option name Threads type spin default 4 min 1 max 8")
        print("option name Eval Dir type string default eval")
        print("usiok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("go"):
        if answer == "crash":
            print("out of memory!", flush=True)
            sys.exit(3)
        if answer == "hang":
            time.sleep(60)
        print("info depth 1 score cp 10 pv 7g7f")
        print("bestmove " + answer, flush=True)
    elif line == "quit":
        break
"""


@pytest.fixture
def fake(tmp_path):
    """Returns ``start(answer, **kwargs) -> UsiEngine`` and the command log."""
    script, log = tmp_path / "fake.py", tmp_path / "log.txt"
    script.write_text(_FAKE_ENGINE)
    engines = []

    def start(answer: str = "7g7f", **kwargs) -> UsiEngine:
        engine = UsiEngine([sys.executable, str(script), str(log), answer], **kwargs)
        engines.append(engine)
        return engine

    yield start, log
    for engine in engines:
        engine.close()


class TestUsiEngine:
    def test_conversation(self, fake):
        start, log = fake
        with start("3c3d", options={"Threads": "1", "Eval Dir": "x"}, go="depth 3") as engine:
            assert engine.name == "Fake Engine"
            engine.new_game()
            board = shogi.Board()
            board.push_usi("7g7f")
            assert engine.choose_move(board, ["7g7f"]).usi() == "3c3d"
        assert log.read_text().splitlines() == [
            "usi", "setoption name Threads value 1", "setoption name Eval Dir value x",
            "isready", "usinewgame", "position startpos moves 7g7f", "go depth 3", "quit",
        ]
        assert engine._process.poll() is not None

    def test_first_move_has_no_moves_list(self, fake):
        start, log = fake
        start().choose_move(shogi.Board(), [])
        assert "position startpos" in log.read_text().splitlines()

    @pytest.mark.parametrize("answer", [RESIGN, DECLARE_WIN])
    def test_resign_and_win(self, fake, answer):
        assert fake[0](answer).choose_move(shogi.Board(), []) == answer

    @pytest.mark.parametrize("answer", ["5i5a", "nonsense", ""])
    def test_illegal_answer_loses(self, fake, answer):
        assert fake[0](answer).choose_move(shogi.Board(), []) == RESIGN

    def test_unknown_option_is_reported(self, fake):
        with pytest.raises(UsiError, match="no option Thread.*It offers.*Threads"):
            fake[0](options={"Thread": "1"})

    def test_implicit_options_are_accepted(self, fake):
        start, log = fake
        start(options={"USI_Hash": "64"})
        assert "setoption name USI_Hash value 64" in log.read_text()

    def test_crash_shows_the_last_output(self, fake):
        engine = fake[0]("crash")
        with pytest.raises(UsiError, match="exited(.|\n)*out of memory!"):
            engine.choose_move(shogi.Board(), [])

    def test_hanging_engine_times_out_and_is_killed(self, fake, monkeypatch):
        engine = fake[0]("hang", move_timeout=0.3)
        with pytest.raises(UsiError, match="did not send 'bestmove' within 0.3 s"):
            engine.choose_move(shogi.Board(), [])
        # Do not spend 5 s on a polite goodbye in this test.
        original = engine._process.wait
        monkeypatch.setattr(
            engine._process, "wait",
            lambda timeout=None: original(timeout and 0.1),
        )
        engine.close()
        assert engine._process.poll() is not None

    def test_missing_program(self):
        with pytest.raises(UsiError, match="Cannot start"):
            UsiEngine("/no/such/engine")

    def test_empty_command(self):
        with pytest.raises(ValueError, match="empty"):
            UsiEngine("")

    def test_runs_in_the_folder_of_the_program(self, tmp_path):
        program = tmp_path / "engine dir" / "engine.sh"
        program.parent.mkdir()
        program.write_text(
            "#!/bin/sh\nread line; echo \"id name $(pwd)\"; echo usiok\n"
            "read line; echo readyok\nread line\n"
        )
        program.chmod(0o755)
        with UsiEngine([str(program)]) as engine:
            assert engine.name == str(program.parent)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TestParsePosition:
    def test_startpos_with_moves(self):
        board = parse_position("startpos moves 7g7f 3c3d")
        assert board.turn == shogi.BLACK
        assert [m.usi() for m in board.move_stack] == ["7g7f", "3c3d"]

    def test_sfen(self):
        assert parse_position(f"sfen {MATED}").is_checkmate()

    def test_sfen_with_moves(self):
        start = shogi.Board().sfen()
        assert (
            parse_position(f"sfen {start} moves 7g7f").sfen()
            == parse_position("startpos moves 7g7f").sfen()
        )

    @pytest.mark.parametrize("text", ["", "sfen", "sfen 9/9", "nonsense", "startpos moves 7g7e"])
    def test_invalid_input(self, text):
        with pytest.raises(ValueError):
            parse_position(text)


class TestCentipawns:
    def test_scale(self):
        assert value_to_centipawns(0.0) == 0
        assert value_to_centipawns(0.5) == -value_to_centipawns(-0.5) == 439  # 75% wins

    def test_certain_results_stay_finite(self):
        assert 3000 < value_to_centipawns(1.0) < 10000


class TestThinkingTime:
    def test_no_clock(self):
        assert thinking_time({"nodes": 100}, True) is None

    def test_byoyomi_keeps_a_reserve(self):
        assert thinking_time({"btime": 0, "wtime": 0, "byoyomi": 10000}, True) == 9.5

    def test_uses_the_clock_of_the_side_to_move(self):
        clock = {"btime": 400_000, "wtime": 40_000, "binc": 0, "winc": 0}
        assert thinking_time(clock, True) == 9.5
        assert thinking_time(clock, False) == 0.5

    def test_increment_never_exceeds_the_remaining_time(self):
        # 2 s left, 10 s are added only after the move.
        assert thinking_time({"btime": 2000, "binc": 10000}, True) == 1.5

    def test_always_positive(self):
        assert thinking_time({"btime": 0, "wtime": 0, "byoyomi": 100}, True) == 0.05


# ---------------------------------------------------------------------------
# Engine side
# ---------------------------------------------------------------------------


def _uniform(board):
    moves = legal_moves_fn(board)
    return {m: 1 / len(moves) for m in moves}, 0.0


def _serve(*lines: str, **kwargs) -> list[str]:
    """Send commands, waiting for each bestmove like a real app does."""
    out: list[str] = []
    moved = threading.Event()

    def write(line: str) -> None:
        out.append(line)
        if line.startswith("bestmove"):
            moved.set()

    def commands():
        for line in lines:
            moved.clear()
            yield line
            if line.startswith("go") and "infinite" not in line and "mate" not in line:
                assert moved.wait(20), "no bestmove"

    UsiServer(lambda: _uniform, write, **kwargs).run(commands())
    return out


class TestUsiServer:
    def test_handshake(self):
        out = _serve("usi", "isready", name="Test")
        assert out[0] == "id name Test"
        assert out[-2:] == ["usiok", "readyok"]

    def test_network_is_loaded_once_and_only_on_isready(self):
        loads = []
        server = UsiServer(lambda: loads.append(1) or _uniform, lambda line: None)
        server.run(["usi"])
        assert loads == []
        server.run(["isready", "isready"])
        assert loads == [1]

    def test_plays_a_legal_move(self):
        out = _serve("position startpos moves 7g7f", "go nodes 5")
        info, best = out
        board = parse_position("startpos moves 7g7f")
        assert shogi.Move.from_usi(best.split()[1]) in board.legal_moves
        assert "nodes 5 " in info and " pv " in info

    def test_simulations_option_limits_the_search(self):
        out = _serve("setoption name Simulations value 3", "position startpos", "go")
        assert int(out[0].split()[4]) <= 3      # fewer if the move is decided earlier

    def test_clock_limits_the_search(self):
        start = time.monotonic()
        _serve("position startpos", "go btime 0 wtime 0 byoyomi 700", simulations=10**6)
        assert time.monotonic() - start < 5

    # Two evaluators: one is sure about 7g7f, the other likes all moves equally.
    @staticmethod
    def _sure(board):
        prior, value = _uniform(board)
        return {m: 0.99 if m.usi() == "7g7f" else 1e-4 for m in prior}, value

    def test_obvious_move_is_played_early(self):
        out: list[str] = []
        server = UsiServer(lambda: self._sure, out.append, simulations=100)
        server._handle("position", "startpos")
        server._handle("go", "")
        server._thread.join(20)
        nodes = int(out[0].split()[4])
        assert 50 <= nodes < 70      # a clear leader is decided after about half
        assert out[1] == "bestmove 7g7f"

    def test_batched_search_keeps_exact_node_counts(self):
        out = _serve("position startpos", "go nodes 50", batch_size=8)
        assert out[-2].split()[4] == "50"

    @pytest.mark.parametrize("go, temperature", [("nodes 100", 0.0), ("", 0.5)])
    def test_no_early_stop_when_it_would_be_wrong(self, go, temperature):
        """Exact node counts are respected; random choice needs all visits."""
        out: list[str] = []
        server = UsiServer(
            lambda: self._sure, out.append, simulations=100, temperature=temperature,
        )
        server._handle("position", "startpos")
        server._handle("go", go)
        server._thread.join(20)
        assert "nodes 100 " in out[0]

    def test_only_legal_move_is_played_at_once(self):
        # The king on 5i is in check from the gold on 5h, which is unprotected
        # and covers every other square: taking it is the only move.
        position = "sfen 4k4/9/9/9/9/9/9/4g4/4K4 b - 1"
        assert len(list(parse_position(position).legal_moves)) == 1
        start = time.monotonic()
        out = _serve(f"position {position}", "go byoyomi 10000", simulations=10**6)
        assert time.monotonic() - start < 2
        assert "nodes 1 " in out[0] and out[1] == "bestmove 5i5h"

    def test_infinite_answers_only_after_stop(self):
        out: list[str] = []
        before_stop = []

        def commands():
            yield "position startpos"
            yield "go infinite"
            time.sleep(0.2)
            before_stop.extend(out)
            yield "stop"

        UsiServer(lambda: _uniform, out.append).run(commands())
        assert before_stop == []
        assert out[-1].startswith("bestmove ") and out[-1] != "bestmove resign"

    def test_resigns_when_mated(self):
        assert _serve(f"position sfen {MATED}", "go nodes 5") == ["bestmove resign"]

    def test_still_moves_after_a_fourfold_repetition(self):
        cycle = "5i5h 5a5b 5h5i 5b5a "
        out = _serve(f"position startpos moves {cycle * 3}", "go nodes 5")
        assert out[-1] != "bestmove resign"

    def test_go_mate_is_declined(self):
        assert _serve("go mate 1000") == ["checkmate notimplemented"]

    def test_bad_input_is_reported_and_survived(self):
        out = _serve("position nonsense", "unknown command", "", "isready")
        assert out[0].startswith("info string error")
        assert out[-1] == "readyok"

    def test_search_error_still_sends_a_move(self):
        def broken(board):
            raise RuntimeError("no GPU")

        out: list[str] = []
        UsiServer(lambda: broken, out.append).run(["position startpos", "go nodes 1"])
        assert "no GPU" in out[0]
        assert out[-1] == "bestmove resign"


# ---------------------------------------------------------------------------
# Matches
# ---------------------------------------------------------------------------


class _Scripted:
    """Plays its first legal move until it gives a final answer."""

    def __init__(self, answer: str, after: int = 1):
        self.answer, self.after, self.games = answer, after, 0

    def new_game(self):
        self.games += 1

    def choose_move(self, board, moves):
        assert len(moves) == board.move_number - 1
        return self.answer if len(moves) >= self.after else legal_moves_fn(board)[0]


class TestPlayGame:
    def test_resigning_loses(self):
        quitter, other = _Scripted(RESIGN, after=0), _Scripted(RESIGN, after=99)
        assert play_game(quitter, other, move_limit=20) == WHITE
        assert play_game(other, quitter, move_limit=20) == BLACK

    def test_declaring_wins(self):
        winner, other = _Scripted(DECLARE_WIN, after=0), _Scripted(RESIGN, after=99)
        assert play_game(winner, other, move_limit=20) == BLACK
        assert play_game(other, winner, move_limit=20) == WHITE

    def test_match_credits_the_right_player_in_both_colors(self):
        a, b = _Scripted(RESIGN, after=99), _Scripted(RESIGN, after=0)
        result = play_match(a, b, num_games=3)      # rounded up to 4
        assert (result.wins_a, result.wins_b, result.draws) == (4, 0, 0)
        assert (result.games_a_as_black, result.games_b_as_black) == (2, 2)
        assert a.games == b.games == 4


class TestScripts:
    def test_match_against_our_own_engine(self, tmp_path, capsys):
        """Both sides of the protocol, in a real match between two processes."""
        checkpoint = tmp_path / "net.pt"
        make_random_checkpoint(
            str(checkpoint), seed=0, num_blocks=1, num_filters=8, value_head_hidden=8,
        )
        engine = (
            f"{sys.executable} {_SCRIPTS}/usi_engine.py --checkpoint {checkpoint} "
            "--name Twin --batch-size 4"
        )
        match_usi.main([
            "--network", str(checkpoint), "--engine", engine,
            "--engine-option", "Simulations=2", "--go", "nodes 2",
            "--engine-rating", "1500", "--num-games", "2",
            "--num-simulations", "2", "--move-limit", "8", "--seed", "0",
        ])
        out = capsys.readouterr().out
        assert "against Twin (go nodes 2)" in out
        assert "Draws:            2" in out            # both stopped at the move limit
        assert "Estimated rating: 1500" in out

    @pytest.mark.skipif(os.name != "posix", reason="needs a Unix shell")
    def test_v3_start_script(self, tmp_path):
        """Works from any folder and through a link, as an app would start it."""
        link = tmp_path / "engine"
        link.symlink_to(os.path.join(_SCRIPTS, "shogidojo-v3.sh"))
        done = subprocess.run(
            [str(link), "--simulations", "7"], input="usi\nquit\n", cwd=tmp_path,
            capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert lines[0] == "id name SeiShinShogi-model-v3"
        assert "Simulations type spin default 7 " in done.stdout   # "$@" is passed on
        assert lines[-1] == "usiok"

    def test_answers_before_pytorch_is_loaded(self, tmp_path):
        """Apps wait only ~10 s for the first answer, so it must not need PyTorch."""
        (tmp_path / "torch.py").write_text("import time; time.sleep(60)")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [str(tmp_path), os.path.join(_REPO_ROOT, "src")]))
        done = subprocess.run(
            [sys.executable, os.path.join(_SCRIPTS, "usi_engine.py"), "--checkpoint", "x"],
            input="usi\nquit\n", env=env, capture_output=True, text=True, timeout=30,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.splitlines()[-1] == "usiok"

    def test_bad_engine_option(self, capsys):
        with pytest.raises(SystemExit):
            match_usi.main(["--network", "x", "--engine", "y", "--engine-option", "Threads"])
        assert "NAME=VALUE" in capsys.readouterr().err
