import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bidding_game import evaluate_game, evaluate_game_vectorized, RobustBehavioralAuctionSolver


def test_out_of_range_bid_is_removed():
    result = evaluate_game(1400.0, 800.0, 800.0)
    assert result["valid_players"] == [1, 2]
    assert result["winners"] == [1, 2]
    assert result["payoffs"] == pytest.approx([0.0, 0.4, 0.4])


def test_bid_outside_band_is_removed():
    result = evaluate_game(900.0, 900.0, 850.0)
    assert result["survivors"] == [0, 1]
    assert result["payoffs"] == pytest.approx([0.45, 0.45, 0.0])


def test_single_survivor_means_no_winner():
    result = evaluate_game(500.0, 900.0, 1300.0)
    assert result["survivors"] == [1]
    assert result["winners"] == []
    assert result["payoffs"] == [0.0, 0.0, 0.0]


def test_less_than_two_valid_bids():
    result = evaluate_game(400.0, 1400.0, 900.0)
    assert result["winners"] == []
    assert result["payoffs"] == [0.0, 0.0, 0.0]


def test_lowest_survivor_wins_and_score_grows_with_bid():
    assert evaluate_game(1000.0, 1300.0, 1300.0)["payoffs"] == pytest.approx([1.0, 0.0, 0.0])
    assert evaluate_game(1200.0, 1300.0, 1300.0)["payoffs"] == pytest.approx([1.2, 0.0, 0.0])


def test_tie_splits_score():
    result = evaluate_game(800.0, 800.0, 900.0)
    assert result["winners"] == [0, 1]
    assert result["payoffs"] == pytest.approx([0.4, 0.4, 0.0])


def test_vectorized_matches_single_game():
    rng = np.random.default_rng(0)
    bids = np.round(rng.uniform(400.0, 1400.0, size=(2000, 3)))
    payoffs, survived = evaluate_game_vectorized(bids)
    for i in range(len(bids)):
        result = evaluate_game(*bids[i])
        assert payoffs[i] == pytest.approx(result["payoffs"], abs=1e-6)
        if len(result["valid_players"]) >= 2:
            assert np.where(survived[i])[0].tolist() == result["survivors"]


def test_behavioral_engine_needs_two_survivors():
    solver = RobustBehavioralAuctionSolver()
    surv, wins, payoff = solver.evaluate_grid_batch(
        np.array([900.0]), np.array([500.0]), np.array([1300.0]), sampled_costs=np.array([600.0])
    )
    assert surv[0, 0]
    assert not wins[0, 0]
    assert payoff[0, 0] == 0.0
