"""Reads the extra information floodgate stores in CSA game records.

python-shogi's CSA parser gives us the moves, but it skips every comment
line (lines starting with ``'``). In floodgate (wdoor) files those
comments hold three things that are valuable for training::

    'black_rate:Suisho+9001...:3503.0      <- player ratings
    'white_rate:gikou+4849...:3420.0
    +2726FU
    T3
    '** 124 -8384FU +2625FU                <- the mover's own evaluation
    ...
    %TORYO
    'summary:toryo:Suisho win:gikou lose   <- the official result

This module extracts them with plain text matching. It never touches a
Shogi board, so it is hundreds of times faster than replaying a game.

**Evaluations** are in centipawn-like units (roughly: 100 = one pawn).
Two conventions were checked on 4,000 games from 2011-2026:

- In the file, a positive number is always good for *Black*, whoever
  moved. We flip the sign for White's moves, so that everywhere else in
  this package a positive value is good for the side to move, like the
  value target.
- The number after a move is the result of the search the engine ran to
  choose it. It therefore describes the position *before* that move,
  which is exactly the position of our training sample.

``1 / (1 + exp(-eval / 400))`` is a good estimate of the win probability.

**Results.** The ``'summary:`` line is written by the server and names
the winner for every way a game can end. The ``%`` line alone is not
enough: it is missing for some games lost on time, and python-shogi does
not understand ``%KACHI`` (a win by declaration, 入玉宣言勝ち). Such games
used to be labelled as draws.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Marks "no evaluation" / "no rating" in int16 arrays, where NaN does not
# exist. It is the smallest int16, which no real value can reach because we
# clip to ±EVAL_LIMIT.
MISSING = -32768

# Engines report mates as huge numbers (100000, 99999999, ...). Anything
# beyond this limit is simply "completely winning", so clipping loses nothing.
EVAL_LIMIT = 32000

_MOVE_RE = re.compile(r"[+-]\d{4}[A-Z]{2}")
_EVAL_RE = re.compile(r"'\*\* (-?\d+)(?:\s+(\S.*))?\s*$")
_RATE_RE = re.compile(r"'(black|white)_rate:.*:(-?\d+(?:\.\d+)?)\s*$")
# Player names may contain ':' or spaces, so anchor on the result words.
_SUMMARY_RE = re.compile(r"'summary:[^:]+:.+ (win|lose|draw):.+ (win|lose|draw)\s*$")


@dataclass
class GameAnnotations:
    """What :func:`parse_annotations` found in one game record.

    Attributes:
        num_moves: Number of move lines in the file.
        winner: ``"b"``, ``"w"``, or ``None`` for a draw / unknown result.
        evals: One entry per move: the mover's evaluation of the position
            before the move, positive = good for the mover.
            :data:`MISSING` if there is none.
        black_rate, white_rate: Player ratings rounded to an integer, or
            :data:`MISSING`.
    """

    num_moves: int
    winner: Optional[str]
    evals: list[int]
    black_rate: int = MISSING
    white_rate: int = MISSING


def _clip(value: float) -> int:
    return int(max(-EVAL_LIMIT, min(EVAL_LIMIT, round(value))))


def _winner_from_special_move(special: Optional[str], black_to_move: bool) -> Optional[str]:
    """Winner according to the ``%`` line that ends a game."""
    to_move, other = ("b", "w") if black_to_move else ("w", "b")
    if special in ("%TORYO", "%TIME_UP", "%ILLEGAL_MOVE"):
        return other          # the side to move resigned / ran out of time / erred
    if special == "%KACHI":
        return to_move        # the side to move declared a win
    if special == "%+ILLEGAL_ACTION":
        return "w"
    if special == "%-ILLEGAL_ACTION":
        return "b"
    return None               # sennichite, interrupted game, ...


def parse_annotations(csa_text: str) -> GameAnnotations:
    """Extract result, evaluations and ratings from one CSA game record.

    Missing or malformed comments are never an error; the corresponding
    fields are just left as :data:`MISSING` / ``None``. This also makes the
    function safe for CSA files that do not come from floodgate.
    """
    evals: list[int] = []
    rates = {"black": MISSING, "white": MISSING}
    special: Optional[str] = None
    summary: Optional[re.Match] = None
    black_to_move = True

    for line in csa_text.split("\n"):
        if not line:
            continue
        first = line[0]
        if first in "+-":
            if _MOVE_RE.match(line):
                evals.append(MISSING)
                black_to_move = first == "-"   # Black moved, so now it is White's turn
            else:
                black_to_move = first == "+"   # a lone "+" / "-": who starts
        elif first == "%":
            special = special or line.strip()
        elif first == "'":
            if line.startswith("'** "):
                match = _EVAL_RE.match(line)
                # Keep only the first evaluation after each move. A bare "0"
                # without a line of play is what engines print for book moves
                # they did not search, so it is not a real evaluation.
                if match and evals and evals[-1] == MISSING:
                    value = int(match[1])
                    if value != 0 or match[2]:
                        mover_is_black = not black_to_move
                        evals[-1] = _clip(value if mover_is_black else -value)
            elif line.startswith("'summary:"):
                summary = _SUMMARY_RE.match(line)
            elif "_rate:" in line:
                match = _RATE_RE.match(line)
                if match:
                    rates[match[1]] = _clip(float(match[2]))

    if summary is not None:
        # The server always lists Black first.
        winner = {"win": "b", "lose": "w", "draw": None}[summary[1]]
    else:
        winner = _winner_from_special_move(special, black_to_move)

    return GameAnnotations(
        num_moves=len(evals), winner=winner, evals=evals,
        black_rate=rates["black"], white_rate=rates["white"],
    )
