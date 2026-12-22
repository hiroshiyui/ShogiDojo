"""Tests for shogi_dojo.alphazero.evaluation — network-vs-network matches.

Coverage goals:
  - MatchResult computes win_rate_a correctly for common cases
    (all wins A, all wins B, all draws, 50/50, custom mix).
  - MatchResult.elo_diff_a_minus_b returns the expected Elo values
    for known score shares (50% → 0 Elo, 75% → ~190, 0% → -inf).
  - run_match plays the requested number of games (rounded up to even),
    alternates Black/White assignments, and returns counts consistent
    with the total.
  - The match handles short move_limit games gracefully (ending in
    draws).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from shogi_dojo.alphazero.evaluation import MatchResult, run_match
from shogi_dojo.alphazero.network import AlphaZeroNetwork
from shogi_dojo.nnue.constants import BLACK, WHITE


# ---------------------------------------------------------------------------
# MatchResult arithmetic
# ---------------------------------------------------------------------------


class TestMatchResult:
    def test_empty_result_gives_half_win_rate(self):
        r = MatchResult(wins_a=0, wins_b=0, draws=0)
        assert r.win_rate_a == 0.5   # documented default for zero games

    def test_all_wins_a_gives_one(self):
        r = MatchResult(wins_a=10, wins_b=0, draws=0)
        assert r.win_rate_a == 1.0

    def test_all_wins_b_gives_zero(self):
        r = MatchResult(wins_a=0, wins_b=10, draws=0)
        assert r.win_rate_a == 0.0

    def test_draws_count_as_half(self):
        r = MatchResult(wins_a=0, wins_b=0, draws=10)
        assert r.win_rate_a == 0.5

    def test_mixed_score(self):
        # 5W 3L 2D → (5 + 1) / 10 = 0.6
        r = MatchResult(wins_a=5, wins_b=3, draws=2)
        assert r.win_rate_a == pytest.approx(0.6)

    def test_total_games(self):
        r = MatchResult(wins_a=3, wins_b=5, draws=2)
        assert r.total_games == 10


class TestEloDifference:
    def test_fifty_percent_is_zero_elo(self):
        r = MatchResult(wins_a=5, wins_b=5, draws=0)
        assert r.elo_diff_a_minus_b == pytest.approx(0.0)

    def test_seventy_five_percent_approx_190_elo(self):
        # Known Elo: 75% score share → about 190.85 Elo.
        r = MatchResult(wins_a=75, wins_b=25, draws=0)
        expected = -400 * math.log10(1.0 / 0.75 - 1.0)
        assert r.elo_diff_a_minus_b == pytest.approx(expected)

    def test_all_wins_is_plus_infinity(self):
        r = MatchResult(wins_a=5, wins_b=0, draws=0)
        assert r.elo_diff_a_minus_b == float("inf")

    def test_all_losses_is_minus_infinity(self):
        r = MatchResult(wins_a=0, wins_b=5, draws=0)
        assert r.elo_diff_a_minus_b == float("-inf")


# ---------------------------------------------------------------------------
# run_match integration
# ---------------------------------------------------------------------------


def _tiny_network() -> AlphaZeroNetwork:
    return AlphaZeroNetwork(num_blocks=1, num_filters=8, value_head_hidden=8)


class TestRunMatchIntegration:
    """Smoke test: two tiny networks play a short match."""

    def test_plays_requested_number_of_games(self):
        # num_games=2, move_limit=4 → games end in draws (no mates possible
        # in 4 plies), match completes fast.
        net_a = _tiny_network()
        net_b = _tiny_network()
        result = run_match(
            net_a, net_b,
            num_games=2,
            num_simulations=2,
            move_limit=4,
            rng=np.random.default_rng(0),
        )
        assert result.total_games == 2

    def test_short_limit_produces_draws(self):
        # At move_limit=4 neither side can checkmate, so all games
        # terminate via the move-limit branch → draws.
        net_a = _tiny_network()
        net_b = _tiny_network()
        result = run_match(
            net_a, net_b,
            num_games=4,
            num_simulations=1,
            move_limit=4,
            rng=np.random.default_rng(0),
        )
        assert result.draws == 4
        assert result.wins_a == 0
        assert result.wins_b == 0

    def test_odd_num_games_rounded_up_to_even(self):
        # Requested 3 → actual 4 (rounded up for balanced color pairing).
        net_a = _tiny_network()
        net_b = _tiny_network()
        result = run_match(
            net_a, net_b,
            num_games=3,
            num_simulations=1,
            move_limit=4,
            rng=np.random.default_rng(0),
        )
        assert result.total_games == 4

    def test_color_assignments_balanced(self):
        # Over an even number of games, each network plays Black exactly
        # half the time.
        net_a = _tiny_network()
        net_b = _tiny_network()
        result = run_match(
            net_a, net_b,
            num_games=4,
            num_simulations=1,
            move_limit=4,
            rng=np.random.default_rng(0),
        )
        assert result.games_a_as_black == 2
        assert result.games_b_as_black == 2


class TestFpuReductionPlumbing:
    """``fpu_reduction`` must reach the search from every entry point."""

    def test_run_match_and_play_game_pass_it_to_mcts(self, monkeypatch):
        from shogi_dojo.alphazero import mcts, self_play

        seen = []
        original = mcts.MCTS.__init__

        def spy(self, *args, **kwargs):
            original(self, *args, **kwargs)
            seen.append(self.fpu_reduction)

        monkeypatch.setattr(mcts.MCTS, "__init__", spy)
        net = _tiny_network()
        run_match(net, net, num_games=2, num_simulations=1, move_limit=2,
                  fpu_reduction=0.25)
        self_play.play_game(net, num_simulations=1, move_limit=2, fpu_reduction=0.3)
        assert seen == [0.25, 0.25, 0.3]

    def test_trainer_reads_it_from_config(self, monkeypatch, tmp_path):
        from shogi_dojo.alphazero import trainer as trainer_module
        from tests.alphazero.test_trainer import _tiny_config

        seen = []

        def fake_play_game(**kwargs):
            seen.append(kwargs["fpu_reduction"])
            return []

        monkeypatch.setattr(trainer_module, "play_game", fake_play_game)
        for value in (None, 0.25):
            cfg = _tiny_config(str(tmp_path))
            cfg["training"]["iterations"] = 1
            if value is not None:   # None: key absent, as in older configs
                cfg["self_play"]["fpu_reduction"] = value
            trainer_module.AlphaZeroTrainer(cfg).train()
        assert seen == [None, 0.25]


class TestTerminalValueToWinner:
    @pytest.mark.parametrize("value, winner", [(-1.0, WHITE), (0.0, None), (1.0, BLACK)])
    def test_winner_for_each_outcome(self, monkeypatch, value, winner):
        # Black is to move at the start, so +1 (White gave perpetual check)
        # means Black wins and -1 means White wins.
        from shogi_dojo.alphazero import evaluation

        monkeypatch.setattr(
            evaluation, "is_terminal_fn", lambda board, move_limit: (True, value),
        )
        assert evaluation._play_one_game(
            None, None, num_simulations=1, move_limit=4, rng=None,
        ) == winner
