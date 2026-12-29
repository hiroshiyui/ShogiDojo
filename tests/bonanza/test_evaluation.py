"""Tests for shogi_dojo.bonanza.evaluation — network-vs-network matches.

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

from shogi_dojo.bonanza import evaluation
from shogi_dojo.bonanza.evaluation import MatchResult, run_match
from shogi_dojo.bonanza.network import AlphaZeroNetwork
from shogi_dojo.bonanza.constants import BLACK, WHITE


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


class TestEloInterval:
    def test_contains_the_estimate(self):
        r = MatchResult(wins_a=60, wins_b=30, draws=10)
        low, high = r.elo_interval
        assert low < r.elo_diff_a_minus_b < high

    def test_known_value_at_fifty_percent(self):
        # 200 decisive games at 50%: score 0.5 +/- 0.0693, about 48 Elo.
        low, high = MatchResult(wins_a=100, wins_b=100, draws=0).elo_interval
        assert high == pytest.approx(48.5, abs=0.5)
        assert low == pytest.approx(-high)

    def test_more_games_narrow_it(self):
        few = MatchResult(wins_a=6, wins_b=4, draws=0).elo_interval
        many = MatchResult(wins_a=600, wins_b=400, draws=0).elo_interval
        assert many[1] - many[0] < few[1] - few[0]

    def test_clean_sweep_gives_one_bound(self):
        # The v2-v1 match: 208-0 means at least about +735 Elo.
        low, high = MatchResult(wins_a=208, wins_b=0, draws=0).elo_interval
        assert low == pytest.approx(735, abs=2)
        assert high == float("inf")
        assert MatchResult(wins_a=0, wins_b=208, draws=0).elo_interval == (-high, -low)

    def test_no_games(self):
        assert MatchResult(0, 0, 0).elo_interval == (float("-inf"), float("inf"))


class TestFpuReductionPlumbing:
    """``fpu_reduction`` must reach the search."""

    def test_run_match_passes_it_to_mcts(self, monkeypatch):
        from shogi_dojo.bonanza import mcts

        seen = []
        original = mcts.MCTS.__init__

        def spy(self, *args, **kwargs):
            original(self, *args, **kwargs)
            seen.append(self.fpu_reduction)

        monkeypatch.setattr(mcts.MCTS, "__init__", spy)
        net = _tiny_network()
        run_match(net, net, num_games=2, num_simulations=1, move_limit=2,
                  fpu_reduction=0.4)
        assert seen == [0.4, 0.4]

    @pytest.mark.parametrize("kwargs, expected", [({}, 0.25), ({"fpu_reduction": None}, None)])
    def test_run_match_default_and_off(self, monkeypatch, kwargs, expected):
        from shogi_dojo.bonanza import mcts

        seen = []
        original = mcts.MCTS.__init__

        def spy(self, *args, **kw):
            original(self, *args, **kw)
            seen.append(self.fpu_reduction)

        monkeypatch.setattr(mcts.MCTS, "__init__", spy)
        net = _tiny_network()
        run_match(net, net, num_games=2, num_simulations=1, move_limit=2, **kwargs)
        assert seen == [expected, expected]


class TestSimulationsPerNetwork:
    """Each network must search with its own simulation count."""

    @pytest.mark.parametrize("sims_b, expected_b", [(None, 2), (5, 5)])
    def test_each_network_gets_its_own_count(self, monkeypatch, sims_b, expected_b):
        from shogi_dojo.bonanza import mcts

        created, seen = [], []
        original_init = mcts.MCTS.__init__
        original_search = mcts.MCTS.search

        def spy_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            created.append(self)          # run_match builds A first, then B

        def spy_search(self, board, num_simulations, **kwargs):
            seen.append(("AB"[created.index(self)], num_simulations))
            return original_search(self, board, num_simulations=num_simulations, **kwargs)

        monkeypatch.setattr(mcts.MCTS, "__init__", spy_init)
        monkeypatch.setattr(mcts.MCTS, "search", spy_search)
        net = _tiny_network()
        # Two games, so each network plays both colors.
        run_match(net, net, num_games=2, num_simulations=2, num_simulations_b=sims_b,
                  move_limit=4)
        assert [who for who, _ in seen[:2]] == ["A", "B"]
        assert "B" in [who for who, _ in seen[len(seen) // 2:][:1]]   # B is Black in game 2
        assert set(seen) == {("A", 2), ("B", expected_b)}


class TestTerminalValueToWinner:
    @pytest.mark.parametrize("value, winner", [(-1.0, WHITE), (0.0, None), (1.0, BLACK)])
    def test_winner_for_each_outcome(self, monkeypatch, value, winner):
        # Black is to move at the start, so +1 (White gave perpetual check)
        # means Black wins and -1 means White wins.
        from shogi_dojo.bonanza import evaluation

        monkeypatch.setattr(
            evaluation, "is_terminal_fn", lambda board, move_limit: (True, value),
        )
        assert evaluation.play_game(None, None, move_limit=4) == winner


def test_batch_size_reaches_each_side(monkeypatch):
    seen = []

    class Recorder(evaluation.NetworkPlayer):
        def __init__(self, network, *args, **kwargs):
            seen.append((network, kwargs["batch_size"]))

    monkeypatch.setattr(evaluation, "NetworkPlayer", Recorder)
    monkeypatch.setattr(evaluation, "play_match", lambda *args: None)
    evaluation.run_match("a", "b", batch_size=16, batch_size_b=1)
    evaluation.run_match("a", "b", batch_size=4)
    assert seen == [("a", 16), ("b", 1), ("a", 4), ("b", 4)]


def test_batched_player_plays_a_legal_game():
    net = AlphaZeroNetwork(num_blocks=1, num_filters=8, value_head_hidden=8)
    result = evaluation.run_match(net, net, num_games=2, num_simulations=12,
                                  move_limit=6, batch_size=4)
    assert result.total_games == 2
