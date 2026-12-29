"""USI: the text protocol that Shogi programs use to talk to each other.

USI (Universal Shogi Interface) is a conversation over standard input and
output, one command per line. The program in charge (a Shogi app, or our
match tool) starts the engine and leads the conversation::

    app:     usi                        "Do you speak USI?"
    engine:  id name ...                its name and options
    engine:  usiok                      "Yes."
    app:     setoption name X value Y
    app:     isready                    "Load everything you need."
    engine:  readyok
    app:     usinewgame
    app:     position startpos moves 7g7f 3c3d
    app:     go nodes 1000              "Think!"
    engine:  info depth 5 score cp 40 pv 2g2f ...
    engine:  bestmove 2g2f
    app:     quit

This module contains both sides:

- :class:`UsiEngine` is the *app* side. It runs another program, such as
  YaneuraOu, as an opponent for our networks.
- :class:`UsiServer` is the *engine* side. It lets Shogi apps play against
  one of our networks (``scripts/bonanza/usi_engine.py``).
"""

from __future__ import annotations

import logging
import math
import queue
import shlex
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import numpy as np
import shogi

from shogi_dojo.bonanza.mcts import MCTS, Node, is_decided, sample_move
from shogi_dojo.bonanza.rules import apply_fn, is_terminal_fn, legal_moves_fn
from shogi_dojo.bonanza.usi_identity import identity_lines

logger = logging.getLogger(__name__)

# What a player may answer instead of a move.
RESIGN = "resign"
DECLARE_WIN = "win"      # entering-king declaration (入玉宣言勝ち)
Choice = Union[shogi.Move, str]

# Options that every USI engine accepts, even if it does not list them.
_IMPLICIT_OPTIONS = {"USI_Hash", "USI_Ponder"}

# The search speed varies, so expect up to 20% more simulations in the
# remaining time than the speed so far suggests (see UsiServer._think).
_SPEED_MARGIN = 1.2


class UsiError(RuntimeError):
    """The engine crashed, stopped answering, or was set up wrongly."""


# ============================================================================
# App side: running another engine
# ============================================================================


class UsiEngine:
    """Runs a USI engine as a child process and asks it for moves.

    Use it as a context manager, so the engine is always shut down:

    .. code-block:: python

        with UsiEngine("./YaneuraOu", {"Threads": "1"}, go="nodes 1000000") as engine:
            engine.new_game()
            move = engine.choose_move(shogi.Board(), [])

    Args:
        command: Program to run, as one string (split like in a shell) or
            as a list.
        options: ``setoption`` values.
        go: The search limit, i.e. what follows ``go``: ``"nodes 100000"``,
            ``"depth 3"``, or ``"btime 0 wtime 0 byoyomi 1000"`` (1 s).
        cwd: Folder to run in. Default: the folder of the program, because
            many engines look for their ``eval`` folder next to it.
        ready_timeout: Seconds to wait for start-up. Loading a large
            evaluation file can take a while.
        move_timeout: Seconds to wait for a move before giving up.
    """

    def __init__(
        self,
        command: str | list[str],
        options: Optional[dict[str, str]] = None,
        go: str = "nodes 100000",
        cwd: Optional[str | Path] = None,
        ready_timeout: float = 120.0,
        move_timeout: float = 300.0,
    ):
        args = shlex.split(command) if isinstance(command, str) else list(command)
        if not args:
            raise ValueError("The engine command is empty.")
        # A path such as ./engine must not depend on the folder we switch to.
        program = Path(args[0])
        if program.exists():
            # absolute() rather than resolve(): following a symbolic link
            # would turn a virtualenv's Python into the system's Python.
            args[0] = str(program.absolute())
            cwd = cwd or program.absolute().parent
        self.name = program.name
        self.go = go
        self.move_timeout = move_timeout
        # The last lines the engine printed, to explain a failure.
        self._recent: deque[str] = deque(maxlen=10)
        self._lines: queue.Queue[Optional[str]] = queue.Queue()

        try:
            self._process = subprocess.Popen(
                args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1,
            )
        except OSError as e:
            raise UsiError(f"Cannot start the engine {args[0]!r}: {e}") from e
        # Reading a pipe blocks, and Python cannot time out a blocked read.
        # A helper thread therefore reads, and we wait on a queue instead.
        threading.Thread(target=self._read_output, daemon=True).start()

        try:
            self._handshake(options or {}, ready_timeout)
        except BaseException:
            self.close()
            raise

    def _read_output(self) -> None:
        for line in self._process.stdout:
            self._lines.put(line.strip())
        self._lines.put(None)      # end of output: the engine has exited

    def _send(self, line: str) -> None:
        try:
            self._process.stdin.write(line + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError) as e:
            raise UsiError(f"{self.name} has exited. {self._last_output()}") from e

    def _last_output(self) -> str:
        return "Its last output was:\n  " + "\n  ".join(self._recent or ["(nothing)"])

    def _wait_for(self, word: str, timeout: float) -> tuple[str, list[str]]:
        """Read until a line starts with ``word``.

        Returns that line, and all lines before it.
        """
        deadline = time.monotonic() + timeout
        before: list[str] = []
        while True:
            try:
                line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise UsiError(
                    f"{self.name} did not send {word!r} within {timeout:g} s. "
                    f"{self._last_output()}"
                ) from None
            if line is None:
                raise UsiError(
                    f"{self.name} exited while we waited for {word!r}. {self._last_output()}"
                )
            self._recent.append(line)
            if line.split(" ", 1)[0] == word:
                return line, before
            before.append(line)

    def _handshake(self, options: dict[str, str], timeout: float) -> None:
        self._send("usi")
        _, lines = self._wait_for("usiok", timeout)
        known = set(_IMPLICIT_OPTIONS)
        for line in lines:
            if line.startswith("id name "):
                self.name = line[len("id name "):]
            elif line.startswith("option name ") and " type " in line:
                known.add(line[len("option name "):line.index(" type ")])
        # Engines ignore names they do not know. A typo would then silently
        # change the opponent's strength, so check here.
        unknown = sorted(set(options) - known)
        if unknown:
            raise UsiError(
                f"{self.name} has no option {', '.join(unknown)}. "
                f"It offers: {', '.join(sorted(known))}."
            )
        for name, value in options.items():
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._wait_for("readyok", timeout)

    def new_game(self) -> None:
        self._send("usinewgame")

    def choose_move(self, board: shogi.Board, moves: list[str]) -> Choice:
        """Ask for a move.

        Args:
            board: The current position. Used only to check the answer.
            moves: All moves since the normal starting position, in USI
                notation. The engine gets the whole game, not only the
                position, because it needs that to recognise repetitions.

        Returns:
            A legal move, :data:`RESIGN` or :data:`DECLARE_WIN`. An illegal
            move loses the game, so it is returned as a resignation.
        """
        self._send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self._send(f"go {self.go}")
        line, _ = self._wait_for("bestmove", self.move_timeout)
        words = line.split()
        answer = words[1] if len(words) > 1 else "(nothing)"
        if answer in (RESIGN, DECLARE_WIN):
            return answer
        for move in legal_moves_fn(board):
            if move.usi() == answer:
                return move
        logger.warning(
            "%s played an illegal move, %s, in %s. It loses this game.",
            self.name, answer, board.sfen(),
        )
        return RESIGN

    def close(self) -> None:
        """Ask the engine to quit; kill it if it does not."""
        if self._process.poll() is None:
            try:
                self._send("quit")
                self._process.wait(timeout=5)
            except (UsiError, subprocess.TimeoutExpired):
                self._process.kill()
                self._process.wait()
        try:
            self._process.stdin.close()
        except OSError:
            pass    # a crashed engine never read our last command; nothing to save

    def __enter__(self) -> "UsiEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ============================================================================
# Engine side: offering our network to Shogi apps
# ============================================================================


def parse_position(text: str) -> shogi.Board:
    """Build a board from the arguments of a ``position`` command.

    ``text`` is ``startpos`` or ``sfen <SFEN>``, optionally followed by
    ``moves <move> <move> ...``. The moves stay on the board's move stack,
    so repetitions are recognised (see ``rules.position_history``).

    Raises:
        ValueError: If the text or one of the moves is not valid.
    """
    setup, _, moves = text.partition("moves")
    words = setup.split()
    if words == ["startpos"]:
        board = shogi.Board()
    elif words and words[0] == "sfen" and len(words) == 5:
        board = shogi.Board(" ".join(words[1:]))
    else:
        raise ValueError(f"Cannot understand the position {text!r}.")
    for usi in moves.split():
        move = shogi.Move.from_usi(usi)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {usi} in {board.sfen()}.")
        board.push(move)
    return board


def value_to_centipawns(value: float) -> int:
    """Convert a network value in [-1, 1] to the scale Shogi apps show.

    This is the inverse of the usual ``win probability = 1 / (1 +
    exp(-centipawns / 400))``, which also fits floodgate's evaluations.
    """
    win_probability = min(max((value + 1) / 2, 1e-4), 1 - 1e-4)
    return round(400 * math.log(win_probability / (1 - win_probability)))


def thinking_time(go: dict[str, int], black_to_move: bool) -> Optional[float]:
    """Seconds to spend on this move, or ``None`` if there is no clock.

    A simple rule: use the per-move time (byoyomi or increment), plus 1/40
    of the main time that is left. Half a second is kept in reserve for
    delays between the app and us, because running out of time loses.
    """
    main_ms = go.get("btime" if black_to_move else "wtime", 0)
    increment_ms = go.get("binc" if black_to_move else "winc", 0)
    byoyomi_ms = go.get("byoyomi", 0)
    if not any(k in go for k in ("btime", "wtime", "byoyomi", "binc", "winc")):
        return None
    budget_ms = byoyomi_ms + increment_ms + main_ms / 40
    # An increment is paid only after the move, so the clock itself has to
    # cover this move.
    available_ms = main_ms + byoyomi_ms
    return max(50.0, min(budget_ms, available_ms) - 500) / 1000


class UsiServer:
    """Answers USI commands with a network and MCTS.

    Args:
        make_evaluate: Called once, at the first ``isready``, to load the
            network. Returns the ``evaluate_fn`` for :class:`MCTS`.
        write: Receives each output line.
        simulations: Default limit of MCTS simulations per move. The app
            can change it with the ``Simulations`` option.
        temperature: 0 always plays the most visited move. Larger values
            add variety, see :func:`~shogi_dojo.bonanza.mcts.sample_move`.
        c_puct, fpu_reduction, batch_size: Search settings, see :class:`MCTS`.
        name: Shown in the app.
    """

    def __init__(
        self,
        make_evaluate: Callable[[], Callable],
        write: Callable[[str], None],
        simulations: int = 800,
        temperature: float = 0.0,
        c_puct: float = 1.5,
        fpu_reduction: Optional[float] = 0.25,
        name: str = "ShogiDojo",
        rng: Optional[np.random.Generator] = None,
        batch_size: int = 1,
    ):
        self._batch_size = batch_size
        self._make_evaluate = make_evaluate
        self._write = write
        self.simulations = simulations
        self.temperature = temperature
        self._c_puct = c_puct
        self._fpu_reduction = fpu_reduction
        self._name = name
        self._rng = rng if rng is not None else np.random.default_rng()
        self._mcts: Optional[MCTS] = None
        self._board = shogi.Board()
        # The search runs in its own thread, so that we can still read a
        # "stop" command while it is thinking.
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def run(self, lines: Iterable[str]) -> None:
        """Handle commands until ``quit`` or the end of the input."""
        try:
            for line in lines:
                command, _, args = line.strip().partition(" ")
                if command == "quit":
                    break
                try:
                    self._handle(command, args)
                except ValueError as e:
                    self._write(f"info string error: {e}")
        finally:
            self._stop_search()

    def _handle(self, command: str, args: str) -> None:
        if command == "usi":
            for line in identity_lines(self._name, self.simulations):
                self._write(line)
        elif command == "setoption":
            words = args.split()
            if len(words) == 4 and words[:2] == ["name", "Simulations"]:
                self.simulations = max(1, int(words[3]))
        elif command == "isready":
            self._ensure_loaded()
            self._write("readyok")
        elif command == "position":
            self._stop_search()
            self._board = parse_position(args)
        elif command == "go":
            self._go(args)
        elif command in ("stop", "ponderhit", "gameover"):
            self._stop_search()
        # USI says to ignore anything unknown.

    def _ensure_loaded(self) -> MCTS:
        if self._mcts is None:
            self._mcts = MCTS(
                evaluate_fn=self._make_evaluate(),
                legal_moves_fn=legal_moves_fn,
                apply_fn=apply_fn,
                # The app decides about move limits, not the engine.
                is_terminal_fn=lambda b: is_terminal_fn(b, move_limit=10**9),
                c_puct=self._c_puct,
                fpu_reduction=self._fpu_reduction,
                batch_size=self._batch_size,
            )
        return self._mcts

    def _stop_search(self) -> None:
        """End a running search and wait until it has sent its move."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def _go(self, args: str) -> None:
        self._stop_search()
        words = args.split()
        if "mate" in words:
            self._write("checkmate notimplemented")
            return
        limits = {
            name: int(value) for name, value in zip(words, words[1:])
            if value.lstrip("-").isdigit()
        }
        # "infinite" and "ponder" mean: think until told to stop.
        endless = "infinite" in words or "ponder" in words
        seconds = None if endless else thinking_time(limits, self._board.turn == shogi.BLACK)
        simulations = 10**9 if endless else max(1, limits.get("nodes", self.simulations))
        # Stopping early keeps the most visited move, so it is only right if
        # that move is played (temperature 0). "go nodes N" asks for exactly
        # N simulations.
        early_stop = not endless and "nodes" not in limits and self.temperature <= 0
        mcts = self._ensure_loaded()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._think,
            args=(mcts, self._board, simulations, seconds, endless, early_stop),
            daemon=True,
        )
        self._thread.start()

    def _think(
        self, mcts: MCTS, board: shogi.Board, simulations: int,
        seconds: Optional[float], endless: bool, early_stop: bool,
    ) -> None:
        move = RESIGN
        start = time.monotonic()
        deadline = math.inf if seconds is None else start + seconds

        def should_stop(root: Node) -> bool:
            now = time.monotonic()
            if self._stop.is_set() or now >= deadline:
                return True
            if not early_stop:
                return False
            # How many simulations could still follow? With a clock, assume
            # the speed so far. A move that got *every* visit is then decided
            # after a bit more than half of the time, others later. The time
            # saved stays on the clock for harder moves.
            done = root.total_visits
            remaining = simulations - done
            if seconds is not None:
                speed = done / max(now - start, 1e-6)
                remaining = min(remaining, speed * (deadline - now) * _SPEED_MARGIN)
            return is_decided(root, remaining)

        try:
            if legal_moves_fn(board):
                root = mcts.search(board, simulations, should_stop=should_stop)
                if root.edges:
                    self._write(_info_line(root, time.monotonic() - start))
                    move = sample_move(
                        root, temperature=self.temperature,
                        greedy=self.temperature <= 0, rng=self._rng,
                    ).usi()
                else:
                    # A fourfold repetition: the game should be over, but
                    # the app asks, so answer with the network's favourite.
                    prior, _ = mcts.evaluate_fn(board)
                    move = max(prior, key=prior.get).usi()
            if endless:
                self._stop.wait()      # USI forbids answering before "stop"
        except Exception as e:         # never leave the app waiting for a move
            logger.exception("The search failed.")
            self._write(f"info string error: {type(e).__name__}: {e}")
        self._write(f"bestmove {move}")


def _info_line(root: Node, seconds: float) -> str:
    """Describe a finished search for the app: score and expected moves."""
    visits = root.total_visits
    pv: list[str] = []
    node: Optional[Node] = root
    value = 0.0
    while node is not None and node.edges and len(pv) < 10:
        move, edge = max(node.edges.items(), key=lambda item: item[1].visit_count)
        if edge.visit_count == 0:
            break
        if not pv:
            value = edge.q_value
        pv.append(move.usi())
        node = edge.child
    return (
        f"info depth {len(pv)} nodes {visits} time {round(seconds * 1000)} "
        f"nps {round(visits / max(seconds, 1e-3))} "
        f"score cp {value_to_centipawns(value)} pv {' '.join(pv)}"
    )
