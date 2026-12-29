"""Network-vs-network evaluation matches.

Plays a configurable number of MCTS-guided games between two networks,
color-swapped for fairness, and reports win/loss/draw counts plus an
Elo-difference estimate. Use it to check that a newly trained network is
really stronger, not just better at predicting moves. The networks may
have different sizes.

Compared with a plain search:

- No Dirichlet noise at the root (we want the clean network judgment).
- Temperature is fixed at a low value (near-greedy play).
- Each "game" is actually two games with colors swapped, to cancel out
  whatever first-move advantage exists.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import shogi
import torch

from shogi_dojo.bonanza.mcts import MCTS, sample_move
from shogi_dojo.bonanza.rules import (
    DEFAULT_MOVE_LIMIT,
    apply_fn,
    is_terminal_fn,
    legal_moves_fn,
    make_evaluate_fn,
)
from shogi_dojo.bonanza.constants import BLACK, WHITE
from shogi_dojo.bonanza.usi import DECLARE_WIN, RESIGN, Choice

logger = logging.getLogger(__name__)

# First Play Urgency penalty used in matches. With 200 simulations per move,
# the v2 network plays about 300 Elo stronger with 0.25 than without it.
DEFAULT_FPU_REDUCTION = 0.25


def _elo_from_score(score: float) -> float:
    """Elo difference that produces the given score share (0 to 1)."""
    if score <= 0.0:
        return float("-inf")
    if score >= 1.0:
        return float("inf")
    return -400.0 * math.log10(1.0 / score - 1.0)


@dataclass
class MatchResult:
    """Outcome of a network-vs-network match.

    Attributes:
        wins_a: Number of games won by network A.
        wins_b: Number of games won by network B.
        draws: Number of drawn games (sennichite, move limit, etc.).
        games_a_as_black: Games played with A as Black (for logging).
        games_b_as_black: Games played with B as Black.
    """

    wins_a: int
    wins_b: int
    draws: int
    games_a_as_black: int = 0
    games_b_as_black: int = 0

    @property
    def total_games(self) -> int:
        return self.wins_a + self.wins_b + self.draws

    @property
    def win_rate_a(self) -> float:
        """A's score share, counting draws as half a win."""
        if self.total_games == 0:
            return 0.5
        return (self.wins_a + 0.5 * self.draws) / self.total_games

    @property
    def elo_diff_a_minus_b(self) -> float:
        """Estimated Elo difference (A minus B) from the score share.

        Uses the standard Elo formula:
            elo_diff = -400 * log10(1 / score - 1)

        Returns +inf if A won everything, -inf if B won everything.
        At 50% score the difference is 0.
        """
        return _elo_from_score(self.win_rate_a)

    @property
    def elo_interval(self) -> tuple[float, float]:
        """95% confidence interval of :attr:`elo_diff_a_minus_b`.

        If one side won every game, only one end is known: the other side's
        true strength could be arbitrarily far away.

        The formula treats the games as independent. If both players always
        answer the same way, games repeat and the real uncertainty is larger.
        """
        n = self.total_games
        if n == 0:
            return float("-inf"), float("inf")
        s = self.win_rate_a
        if s in (0.0, 1.0):
            # "Rule of three" idea: with a true score of 0.05 ** (1 / n), a
            # clean sweep would still happen 5% of the time.
            limit = _elo_from_score(0.05 ** (1 / n))
            return (limit, float("inf")) if s == 1.0 else (float("-inf"), -limit)
        variance = (
            self.wins_a * (1.0 - s) ** 2
            + self.wins_b * s ** 2
            + self.draws * (0.5 - s) ** 2
        ) / n
        margin = 1.96 * math.sqrt(variance / n)
        return _elo_from_score(s - margin), _elo_from_score(s + margin)

    def summary(self) -> str:
        """Human-readable one-line summary for logging."""
        return (
            f"A: {self.wins_a}W {self.wins_b}L {self.draws}D  "
            f"(score {self.win_rate_a * 100:.1f}%, "
            f"Elo_A-Elo_B ≈ {self.elo_diff_a_minus_b:+.0f})"
        )


class Player(Protocol):
    """Anything that can play a match: a network or a USI engine."""

    def new_game(self) -> None:
        """Called before every game."""

    def choose_move(self, board: shogi.Board, moves: list[str]) -> Choice:
        """Return a legal move, ``RESIGN`` or ``DECLARE_WIN``.

        ``moves`` lists the whole game so far in USI notation.
        """


class NetworkPlayer:
    """Plays with one of our networks and MCTS.

    Args:
        network: The network.
        num_simulations: MCTS simulations per move.
        temperature: Near-zero for sharp play, 1.0 for diverse play.
        c_puct, fpu_reduction, batch_size: Search settings, see :class:`MCTS`.
        move_limit: Ply cap per game, so the search knows about it.
        device: Inference device.
        rng: Optional NumPy RNG for reproducibility.
    """

    def __init__(
        self,
        network: torch.nn.Module,
        num_simulations: int = 200,
        temperature: float = 0.1,
        c_puct: float = 1.5,
        fpu_reduction: float | None = DEFAULT_FPU_REDUCTION,
        move_limit: int = DEFAULT_MOVE_LIMIT,
        device: torch.device | str = "cpu",
        rng: Optional[np.random.Generator] = None,
        batch_size: int = 1,
    ):
        self.num_simulations = num_simulations
        self.temperature = temperature
        self.rng = rng if rng is not None else np.random.default_rng()
        self.mcts = MCTS(
            evaluate_fn=make_evaluate_fn(network, device=device),
            legal_moves_fn=legal_moves_fn,
            apply_fn=apply_fn,
            is_terminal_fn=lambda b: is_terminal_fn(b, move_limit=move_limit),
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            batch_size=batch_size,
        )

    def new_game(self) -> None:
        pass    # every search starts from scratch, so there is nothing to reset

    def choose_move(self, board: shogi.Board, moves: list[str]) -> Choice:
        root = self.mcts.search(
            board,
            num_simulations=self.num_simulations,
            dirichlet_alpha=None,   # no noise during evaluation
            dirichlet_epsilon=0.0,
            rng=self.rng,
        )
        return sample_move(root, temperature=self.temperature, greedy=False, rng=self.rng)


def play_game(black: Player, white: Player, move_limit: int) -> Optional[int]:
    """Play one game, return winner (BLACK, WHITE, or None for draw)."""
    board = shogi.Board()
    moves: list[str] = []

    while True:
        is_term, terminal_value = is_terminal_fn(board, move_limit=move_limit)
        side_to_move, other_side = (
            (BLACK, WHITE) if board.turn == shogi.BLACK else (WHITE, BLACK)
        )
        if is_term:
            # terminal_value is from the perspective of the side to move:
            # -1 means it lost, 0 means a draw, and +1 means it won because
            # the opponent gave perpetual check.
            if terminal_value == 0.0 or terminal_value is None:
                return None
            return side_to_move if terminal_value > 0 else other_side

        choice = (black if side_to_move == BLACK else white).choose_move(board, moves)
        if choice == RESIGN:
            return other_side
        if choice == DECLARE_WIN:
            # rules.py does not implement the entering-king declaration yet
            # (see doc/TODO.md), so we have to trust the player.
            logger.warning("A player declared an entering-king win; accepted unchecked.")
            return side_to_move
        moves.append(choice.usi())
        board = apply_fn(board, choice)


def play_match(
    player_a: Player,
    player_b: Player,
    num_games: int,
    move_limit: int = DEFAULT_MOVE_LIMIT,
) -> MatchResult:
    """Play games in color-swapped pairs, A being Black in the first of each.

    This cancels out whatever opening-color advantage exists in Shogi.
    ``num_games`` is rounded up to an even number so that every game has a
    partner.
    """
    num_games += num_games % 2
    result = MatchResult(wins_a=0, wins_b=0, draws=0)
    for game_idx in range(num_games):
        a_plays_black = game_idx % 2 == 0
        player_a.new_game()
        player_b.new_game()
        if a_plays_black:
            winner = play_game(player_a, player_b, move_limit)
            result.games_a_as_black += 1
        else:
            winner = play_game(player_b, player_a, move_limit)
            result.games_b_as_black += 1

        if winner is None:
            result.draws += 1
        elif (winner == BLACK) == a_plays_black:
            result.wins_a += 1
        else:
            result.wins_b += 1

        if (game_idx + 1) % 10 == 0:
            logger.info(
                "  match progress: %d/%d games complete  "
                "(A:%d W, B:%d W, %d D)",
                game_idx + 1, num_games, result.wins_a, result.wins_b, result.draws,
            )
    return result


def run_match(
    network_a: torch.nn.Module,
    network_b: torch.nn.Module,
    num_games: int = 40,
    num_simulations: int = 200,
    c_puct: float = 1.5,
    move_limit: int = DEFAULT_MOVE_LIMIT,
    temperature: float = 0.1,
    fpu_reduction: float | None = DEFAULT_FPU_REDUCTION,
    device: torch.device | str = "cpu",
    rng: Optional[np.random.Generator] = None,
    num_simulations_b: Optional[int] = None,
    batch_size: int = 1,
    batch_size_b: Optional[int] = None,
) -> MatchResult:
    """Play ``num_games`` games between two networks, color-swapped.

    Games are played in pairs: the first game of each pair has A as
    Black, the second has B as Black. This cancels out whatever
    opening-color advantage exists in Shogi.

    Args:
        network_a: First network.
        network_b: Second network.
        num_games: Total number of games. Rounded up to an even number
            so every game has a color-swapped partner.
        num_simulations: MCTS simulations per move, for both networks
            unless ``num_simulations_b`` is given.
        c_puct: PUCT exploration constant.
        move_limit: Ply cap per game.
        temperature: Near-zero for sharp play, 1.0 for diverse play.
            0.1 is a reasonable default for evaluation matches.
        fpu_reduction: First Play Urgency penalty (default 0.25), or
            ``None`` to score untried moves as ``Q = 0``. See
            :func:`~shogi_dojo.bonanza.mcts.first_play_value`.
        device: Inference device.
        rng: Optional NumPy RNG for reproducibility.
        num_simulations_b: Simulations per move for network B only. Use it
            for a match with equal *thinking time*: if A needs 3 times as
            long per position as B, give B 3 times as many simulations.
            ``None`` means the same as A.
        batch_size: Leaves per network call, see :class:`MCTS`.
        batch_size_b: The same for network B only. ``None`` means the same
            as A. Use it with one network on both sides to measure what
            batching costs or gains.

    Returns:
        :class:`MatchResult` with win/loss/draw counts and Elo estimate.
    """
    rng = rng if rng is not None else np.random.default_rng()
    if num_simulations_b is None:
        num_simulations_b = num_simulations
    if batch_size_b is None:
        batch_size_b = batch_size

    def player(network: torch.nn.Module, simulations: int, batch: int) -> NetworkPlayer:
        return NetworkPlayer(
            network, simulations, temperature=temperature, c_puct=c_puct,
            fpu_reduction=fpu_reduction, move_limit=move_limit, device=device, rng=rng,
            batch_size=batch,
        )

    return play_match(
        player(network_a, num_simulations, batch_size),
        player(network_b, num_simulations_b, batch_size_b),
        num_games, move_limit,
    )
