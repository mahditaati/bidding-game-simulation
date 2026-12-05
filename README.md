# Bidding Game Simulation

[![tests](https://github.com/mahditaati/bidding-game-simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/mahditaati/bidding-game-simulation/actions/workflows/tests.yml)

Started as a bonus task of the Engineering Probability and Statistics course at the University of Tehran (Summer 2026).
The task only asked each student to submit one bid with a short reasoning. I turned the game into code to choose my bid.

## The game

- Players play in groups of 3. The base price is 1000 (million toman).
- A bid must be between 500 and 1300, otherwise the player is out.
- The mean and standard deviation are computed from the valid bids plus the base price 1000.
- Every bid outside `[mean - std, mean + std]` is out.
- If fewer than two bids are left, there is no winner.
- The lowest bid left wins. Score = winning bid / base price (times the bonus), so a higher winning bid gives more score.
- Equal winning bids share the score.

So you want a high bid, but not so high that someone else is lower, and not so far from the others that you fall out of the band.

## What is implemented

1. Game engine: the rules above for one game and a vectorized version for many games at once (NumPy).
2. Self-play: fictitious play with Monte Carlo, each player plays the best response to the others' past bids.
3. Analysis: convergence plot, score of one player deviating from the others, collusion test.
4. Behavioral model: a population of level-k players (L0, L1, Conservative, Near-Nash) with human biases
   (anchoring, round numbers, small undercuts), private costs and a winner's curse penalty.
   It searches the best bid against this population, runs 10,000 simulated matches, a bootstrap
   confidence interval, a sensitivity surface and a few sanity checks.

The behavioral parameters (population shares, costs, biases) are my own assumptions, not data.

## Results

Self-play (Part 2) keeps moving down: after 100 iterations it is at about 745 and has not converged.
Bidding a little under the others pays more, which the deviation plot shows.
If all three bid the same price, the only stable points are 500 and 1000: at 500 nobody can go lower,
and at exactly 1000 the band has zero width, so any other bid is out.

![Self-play](docs/self-play.png)

With real players who do not all think the same way (Part 4), the best bid is about 850
(850 to 854 for different weightings of profit, win and survival).

![Behavioral model](docs/behavioral.png)

My submitted bid was 840, from an earlier version of this code, and it got the full bonus mark.

## How to run

```bash
pip install -r requirements.txt
python bidding_game.py
```

The full run takes about a minute and writes `auction_simulation_results.csv` and `final_auction_report.json`.
The same code with all outputs and plots is in `bidding_game.ipynb`.

Tests for the game rules:

```bash
pip install pytest
pytest
```

## Files

- `bidding_game.py`: all four parts
- `bidding_game.ipynb`: the same code as a notebook, with outputs
- `tests/test_rules.py`: tests for the game rules
- `docs/`: plots used in this README
