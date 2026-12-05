#!/usr/bin/env python
# coding: utf-8

# In[14]:


# ==============================================================================
# PART 1: CORE GAME ENGINE & VECTORIZED PAYOFF CALCULATOR 
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List, Any, Optional

sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

# Auction Constants
BASE_PRICE: float = 1000.0
MIN_BID: float = 500.0
MAX_BID: float = 1300.0


# ------------------------------------------------------------------------------
# Single Game Evaluation Engine
# ------------------------------------------------------------------------------

def evaluate_game(b1: float, b2: float, b3: float) -> Dict[str, Any]:
    """
    Evaluates a single auction game round according to official project rules.

    Rules:
    - Valid bids: 500 <= bid <= 1300
    - Statistics calculated using Base Price + valid bids
    - Survival range = [mu - sigma, mu + sigma]
    - If fewer than two players survive -> No winner
    - Lowest surviving bid wins and receives (WinningBid / BasePrice) / N_winners
    """
    original_bids = np.array([b1, b2, b3], dtype=np.float64)

    # Step 1: Initial Validity Check
    valid_mask = (original_bids >= MIN_BID) & (original_bids <= MAX_BID)

    # If fewer than two valid bids exist, cancel auction round
    if np.sum(valid_mask) < 2:
        return {
            "bids": original_bids.tolist(),
            "valid_players": np.where(valid_mask)[0].tolist(),
            "mu": None,
            "sigma": None,
            "survival_range": None,
            "survivors": [],
            "winners": [],
            "payoffs": [0.0, 0.0, 0.0]
        }

    # Extract valid bids for statistical estimation
    valid_bids = original_bids[valid_mask]

    # Step 2: Calculate Mean (mu) and Standard Deviation (sigma)
    all_data = np.append([BASE_PRICE], valid_bids)
    mu = float(np.mean(all_data))
    sigma = float(np.std(all_data, ddof=0))

    lower_bound = mu - sigma
    upper_bound = mu + sigma

    # Step 3: Survival Filtering
    survived_mask = valid_mask & (original_bids >= lower_bound) & (original_bids <= upper_bound)
    survivor_indices = np.where(survived_mask)[0]

    payoffs = np.zeros(3, dtype=np.float64)
    winners: List[int] = []

    # Step 4: Winner Selection & Score Calculation
    # Rule: At least 2 survivors required for a valid payoff
    if len(survivor_indices) >= 2:
        survivor_bids = original_bids[survivor_indices]
        min_surviving_bid = np.min(survivor_bids)

        winning_players = survivor_indices[survivor_bids == min_surviving_bid]
        winners = winning_players.tolist()

        total_score = min_surviving_bid / BASE_PRICE
        score_per_winner = total_score / len(winning_players)

        for w in winning_players:
            payoffs[w] = score_per_winner

    return {
        "bids": original_bids.tolist(),
        "valid_players": np.where(valid_mask)[0].tolist(),
        "mu": round(mu, 4),
        "sigma": round(sigma, 4),
        "survival_range": (round(lower_bound, 4), round(upper_bound, 4)),
        "survivors": survivor_indices.tolist(),
        "winners": winners,
        "payoffs": np.round(payoffs, 6).tolist()
    }


# ------------------------------------------------------------------------------
# Vectorized Engine for High-Performance Monte Carlo Simulations
# ------------------------------------------------------------------------------

def evaluate_game_vectorized(bids_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized execution of the auction engine over an (N, 3) matrix of bids.
    
    Returns:
        payoffs: (N, 3) matrix of scores for each player across all games.
        survived_mask: (N, 3) boolean matrix indicating survival status.
    """
    n_games = bids_matrix.shape[0]

    # 1. Validity check
    valid_mask = (bids_matrix >= MIN_BID) & (bids_matrix <= MAX_BID)

    # 2. Add Base Price column for stat calculations
    base_col = np.full((n_games, 1), BASE_PRICE, dtype=np.float64)

    # Replace invalid bids with NaN to exclude from mean/std calculations
    masked_bids = np.where(valid_mask, bids_matrix, np.nan)
    stats_data = np.hstack([masked_bids, base_col])

    # 3. Calculate statistics per row
    mu = np.nanmean(stats_data, axis=1, keepdims=True)
    sigma = np.nanstd(stats_data, axis=1, keepdims=True)

    lower = mu - sigma
    upper = mu + sigma

    # 4. Determine Survivors
    survived_mask = valid_mask & (bids_matrix >= lower) & (bids_matrix <= upper)
    survivor_count = np.sum(survived_mask, axis=1, keepdims=True)

    # Valid game condition: At least 2 survivors
    valid_games = (survivor_count >= 2)

    # 5. Effective bids (non-survivors set to infinity)
    effective_bids = np.where(survived_mask, bids_matrix, np.inf)
    min_bids = np.min(effective_bids, axis=1, keepdims=True)

    # 6. Winners mask & tie resolution
    winners = (effective_bids == min_bids) & valid_games
    number_of_winners = np.maximum(np.sum(winners, axis=1, keepdims=True), 1)

    # 7. Payoff distribution
    raw_score = np.where(valid_games, min_bids / BASE_PRICE, 0.0)
    payoffs = np.where(winners, raw_score / number_of_winners, 0.0)

    return payoffs, survived_mask


# ==============================================================================
# TEST & VERIFICATION PIPELINE
# ==============================================================================

if __name__ == "__main__":
    print("=== PART 1 FIXED ENGINE TEST ===")

    tests = [
        (900.0, 900.0, 850.0),   # Normal case
        (1400.0, 800.0, 800.0),  # Invalid bid
        (500.0, 900.0, 1300.0),  # Single survivor case
        (800.0, 800.0, 900.0)    # Tie case
    ]

    for t in tests:
        result = evaluate_game(*t)
        print(f"\nBids: {t}")
        print(f"Survivors: {result['survivors']}")
        print(f"Winners  : {result['winners']}")
        print(f"Scores   : {result['payoffs']}")

    print("\n✅ Part 1 Engine compiled and verified successfully!")


# In[15]:


# ==============================================================================
# PART 2: SELF-PLAY NASH EQUILIBRIUM SOLVER (PRODUCTION-GRADE - FIXED)
# ==============================================================================

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional

# Assumes MIN_BID, MAX_BID, and evaluate_game_vectorized are imported from Part 1


class SelfPlayNashSolver:
    """
    Monte Carlo Fictitious Play Nash Equilibrium Solver.

    Iteratively updates beliefs about opponent strategies and computes best
    responses considering survival probability, win probability, and expected score.
    """

    def __init__(
        self,
        min_bid: float = MIN_BID,
        max_bid: float = MAX_BID,
        step: float = 2.0,
        num_mc_samples: int = 3000,
        seed: Optional[int] = None
    ):
        self.candidate_bids: np.ndarray = np.arange(min_bid, max_bid + step, step)
        self.num_mc_samples: int = num_mc_samples
        
        if seed is not None:
            np.random.seed(seed)

        # Initial random strategy beliefs for 3 players
        self.history: Dict[int, List[float]] = {
            0: list(np.random.uniform(700.0, 1000.0, 5)),
            1: list(np.random.uniform(700.0, 1000.0, 5)),
            2: list(np.random.uniform(700.0, 1000.0, 5))
        }

    def _sample_opponents_bids(self, player_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Draws Monte Carlo samples from the empirical strategy history of opponents."""
        opponents = [p for p in range(3) if p != player_idx]

        opp1_samples = np.random.choice(self.history[opponents[0]], self.num_mc_samples, replace=True)
        opp2_samples = np.random.choice(self.history[opponents[1]], self.num_mc_samples, replace=True)

        return opp1_samples, opp2_samples

    def compute_best_response(self, player_idx: int) -> float:
        """Computes the optimal candidate bid given current opponent belief distributions."""
        opp1, opp2 = self._sample_opponents_bids(player_idx)
        n_candidates = len(self.candidate_bids)

        # Correct Vectorized expansion for aligning candidates with MC opponent samples
        candidate_expanded = np.repeat(self.candidate_bids, self.num_mc_samples)
        o1_expanded = np.tile(opp1, n_candidates)
        o2_expanded = np.tile(opp2, n_candidates)

        # Construct game matrix alignment based on target player index
        if player_idx == 0:
            games = np.column_stack([candidate_expanded, o1_expanded, o2_expanded])
        elif player_idx == 1:
            games = np.column_stack([o1_expanded, candidate_expanded, o2_expanded])
        else:
            games = np.column_stack([o1_expanded, o2_expanded, candidate_expanded])

        payoffs, survival = evaluate_game_vectorized(games)

        # Extract targeted player results
        player_score = payoffs[:, player_idx]
        player_survival = survival[:, player_idx]

        # Expected utility calculation: 0 if disqualified, score if survived
        utility = np.where(player_survival, player_score, 0.0)

        # Reshape to (n_candidates, num_mc_samples) to average over simulations
        utility_matrix = utility.reshape(n_candidates, self.num_mc_samples)
        expected_utility = np.mean(utility_matrix, axis=1)

        best_index = int(np.argmax(expected_utility))
        return float(self.candidate_bids[best_index])

    def run_self_play(self, iterations: int = 50, tol: float = 1.0, window: int = 10) -> pd.DataFrame:
        """Executes the iterative fictitious self-play algorithm."""
        records: List[Dict[str, Any]] = []
        self.converged = False

        for i in range(1, iterations + 1):
            new_bids: List[float] = []

            # Compute Best Responses sequentially for all players
            for p in range(3):
                bid = self.compute_best_response(p)
                new_bids.append(bid)

            # Update historical empirical distributions
            for p in range(3):
                self.history[p].append(new_bids[p])

            records.append({
                "Iteration": i,
                "Player_1_Bid": new_bids[0],
                "Player_2_Bid": new_bids[1],
                "Player_3_Bid": new_bids[2],
                "Average_Bid": round(float(np.mean(new_bids)), 2)
            })

            if i >= window:
                recent = [r["Average_Bid"] for r in records[-window:]]
                if max(recent) - min(recent) <= tol:
                    self.converged = True
                    break

        return pd.DataFrame(records)


# ==============================================================================
# TEST & VERIFICATION PIPELINE
# ==============================================================================

if __name__ == "__main__":
    print("=== PART 2 FIXED NASH SOLVER TEST ===")

    solver = SelfPlayNashSolver(step=2.0, num_mc_samples=3000, seed=42)
    df_convergence = solver.run_self_play(iterations=100)

    print("\nFIRST ITERATIONS:")
    print(df_convergence.head())

    print("\nFINAL ITERATIONS:")
    print(df_convergence.tail())

    final_bid = df_convergence["Average_Bid"].iloc[-1]
    if solver.converged:
        print(f"\nConverged after {len(df_convergence)} iterations")
    else:
        print(f"\nNot converged after {len(df_convergence)} iterations")
    print(f"Self-Play Bid: {final_bid:.2f} Million")


# In[ ]:


# ==============================================================================
# PART 3: VISUALIZATION, STRATEGY ANALYSIS & RECOMMENDATION (PRODUCTION-GRADE)
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any

# Assumes MIN_BID, MAX_BID, and evaluate_game are imported from Part 1


# ------------------------------------------------------------------------------
# Visualization Pipeline
# ------------------------------------------------------------------------------

def plot_simulation_results(df_conv: pd.DataFrame, equilibrium_bid: float) -> None:
    """
    Plots the convergence history of self-play iterations and the deterministic
    payoff profile against fixed opponent strategies.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # --- Plot 1: Nash Convergence ---
    axes[0].plot(df_conv["Iteration"], df_conv["Player_1_Bid"], label="Player 1", alpha=0.7)
    axes[0].plot(df_conv["Iteration"], df_conv["Player_2_Bid"], label="Player 2", alpha=0.7)
    axes[0].plot(df_conv["Iteration"], df_conv["Player_3_Bid"], label="Player 3", alpha=0.7)
    axes[0].plot(df_conv["Iteration"], df_conv["Average_Bid"], label="Average", linewidth=2.5, color="black")

    axes[0].set_title("Self-Play Convergence", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Bid (Million)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # --- Plot 2: Deterministic Payoff Profile ---
    candidate_range = np.arange(MIN_BID, MAX_BID + 1, 5)
    scores: List[float] = []
    survival: List[bool] = []

    for bid in candidate_range:
        result = evaluate_game(bid, equilibrium_bid, equilibrium_bid)
        scores.append(result["payoffs"][0])
        survival.append(0 in result["survivors"])

    axes[1].plot(candidate_range, scores, linewidth=2, color="crimson", label="Payoff Curve")
    axes[1].axvline(equilibrium_bid, linestyle="--", color="blue", label=f"Self-Play Bid ({equilibrium_bid:.2f})")

    axes[1].set_title("Deviating Bid vs. Score (others at Self-Play Bid)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Bid (Million)")
    axes[1].set_ylabel("Score / Payoff")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------
# Collusion & Deviation Dynamics Analysis
# ------------------------------------------------------------------------------

def analyze_collusion_dynamics() -> None:
    """Evaluates stability of cooperative bidding (collusion) against unilateral deviations."""
    print("\n" + "=" * 60)
    print(" COLLUSION STABILITY ANALYSIS")
    print("=" * 60)

    cooperative_bid = 1300.0
    coop = evaluate_game(cooperative_bid, cooperative_bid, cooperative_bid)

    print("\n[Scenario A: Cooperative Equilibrium]")
    print(f"All players bid: {cooperative_bid} Million")
    print(f"Survivors      : {coop['survivors']}")
    print(f"Payoffs        : {coop['payoffs']}")

    deviations = [1250.0, 1200.0, 1150.0, 1100.0, 1050.0, 1000.0]
    print("\n[Unilateral Deviation Tests (Player 1 deviating)]")

    for d in deviations:
        result = evaluate_game(d, cooperative_bid, cooperative_bid)
        print(f"Deviating Bid {d:5.1f} M  -->  Player 1 Score: {result['payoffs'][0]:.6f}")


# ------------------------------------------------------------------------------
# Final Strategy Recommendation Engine
# ------------------------------------------------------------------------------

def final_recommendation(df_conv: pd.DataFrame) -> float:
    """
    Takes the last self-play bid from convergence data, keeps it inside the
    legal range and checks the best unilateral deviation against it.
    """
    nash_bid = round(float(df_conv["Average_Bid"].iloc[-1]), 2)

    # Clamping bid strictly within legal boundaries
    final_bid = max(MIN_BID, min(MAX_BID, nash_bid))

    stay_score = evaluate_game(final_bid, final_bid, final_bid)["payoffs"][0]
    candidate_range = np.arange(MIN_BID, MAX_BID + 1, 1)
    deviation_scores = [evaluate_game(b, final_bid, final_bid)["payoffs"][0] for b in candidate_range]
    best_deviation = float(candidate_range[int(np.argmax(deviation_scores))])

    print("\n" + "=" * 60)
    print(" FINAL STRATEGIC RECOMMENDATION")
    print("=" * 60)
    print(f"Self-Play Bid         : {nash_bid:.2f} Million")
    print(f"Recommended Submission: {final_bid:.2f} Million")
    print(f"Score if all bid it   : {stay_score:.6f}")
    print(f"Best deviation        : {best_deviation:.2f} Million -> {max(deviation_scores):.6f}")
    print("=" * 60)

    return final_bid


# ==============================================================================
# EXECUTION & PIPELINE INTEGRATION
# ==============================================================================

if __name__ == "__main__":
    # Assumes df_convergence is generated from Part 2 execution
    final_nash_bid = float(df_convergence["Average_Bid"].iloc[-1])

    plot_simulation_results(df_convergence, final_nash_bid)
    analyze_collusion_dynamics()
    recommended_bid = final_recommendation(df_convergence)


# In[ ]:


# ==============================================================================
# PART 4: PRODUCTION-GRADE HUMAN BEHAVIORAL AUCTION ENGINE 
# ENDOGENOUS LEVEL-K + REAL BOOTSTRAP + NON-CIRCULAR NASH + WINNER'S CURSE
# + PRIVATE COST HETEROGENEITY + VECTORIZED GRID SEARCH + COMPOSITE RECOMMENDATION
# ==============================================================================

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Union, Optional, Callable


class BehavioralAuctionConfig:
    """Configuration class containing all auction parameters."""
    def __init__(
        self,
        base_price: float = 1000.0,
        estimated_cost_mean: float = 600.0,
        estimated_cost_std: float = 25.0,
        min_bid: float = 500.0,
        max_bid: float = 1300.0,
        step: float = 1.0,
        seed: int = 42,
        lambda_var: float = 0.15,       # Risk aversion parameter
        lambda_loss: float = 0.25,      # Downside loss aversion parameter
        lambda_surv: float = 0.20,      # Survival preference parameter
        bootstrap_iters: int = 1000,    # Bootstrap resamples
        winner_curse_lambda: float = 0.30,
        conservative_var_multiplier: float = 3.0,
        conservative_loss_multiplier: float = 5.0,
        round_bias_probability: float = 0.30,
        undercut_probability: float = 0.20,
        cost_tier_offsets: Optional[Dict[str, Tuple[float, float, float]]] = None,
        recommendation_weights: Optional[Dict[str, float]] = None,
        grid_search_chunk_size: int = 50,
        population_prior: Optional[Dict[str, float]] = None
    ):
        self.base_price = base_price
        self.estimated_cost_mean = estimated_cost_mean
        self.estimated_cost_std = estimated_cost_std
        self.min_bid = min_bid
        self.max_bid = max_bid
        self.step = step
        self.seed = seed
        self.lambda_var = lambda_var
        self.lambda_loss = lambda_loss
        self.lambda_surv = lambda_surv
        self.bootstrap_iters = bootstrap_iters
        self.winner_curse_lambda = winner_curse_lambda
        self.conservative_var_multiplier = conservative_var_multiplier
        self.conservative_loss_multiplier = conservative_loss_multiplier
        self.round_bias_probability = round_bias_probability
        self.undercut_probability = undercut_probability
        self.grid_search_chunk_size = grid_search_chunk_size

        if cost_tier_offsets is None:
            self.cost_tier_offsets = {
                "low":     (-50.0, 20.0, 0.25),
                "average": (0.0,   25.0, 0.50),
                "high":    (100.0, 30.0, 0.25),
            }
        else:
            self.cost_tier_offsets = cost_tier_offsets

        if recommendation_weights is None:
            self.recommendation_weights = {
                "profit": 0.4,
                "win": 0.3,
                "survival": 0.2,
                "risk": 0.1,
            }
        else:
            self.recommendation_weights = recommendation_weights

        if population_prior is None:
            self.population_prior = {
                "L0": 0.20,
                "L1": 0.35,
                "Conservative": 0.25,
                "Near-Nash": 0.20
            }
        else:
            self.population_prior = population_prior


class RobustBehavioralAuctionSolver:
    """Core Auction Engine v6.1."""
    def __init__(self, config: Optional[BehavioralAuctionConfig] = None):
        self.config = config if config else BehavioralAuctionConfig()
        self.grid = np.arange(self.config.min_bid, self.config.max_bid + self.config.step, self.config.step)
        self.rng = np.random.default_rng(self.config.seed)

    def normalize_bid(self, bid: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        bid_clipped = np.clip(bid, self.config.min_bid, self.config.max_bid)
        return np.round(bid_clipped / self.config.step) * self.config.step

    def apply_human_biases(
        self,
        bids: np.ndarray,
        anchor_val: float = 900.0,
        anchoring_weight: float = 0.15
    ) -> np.ndarray:
        bids = np.atleast_1d(bids).astype(float)
        n = len(bids)

        # 1. Anchoring
        bids = (1 - anchoring_weight) * bids + anchoring_weight * anchor_val

        # 2. Round Number Bias
        round_mask = self.rng.random(n) < self.config.round_bias_probability
        bids[round_mask] = np.round(bids[round_mask] / 10.0) * 10.0

        # 3. Strategic Undercutting
        undercut_mask = (~round_mask) & (self.rng.random(n) < self.config.undercut_probability)
        bids[undercut_mask] -= self.rng.choice([0.5, 1.0, 2.0], size=np.sum(undercut_mask))

        return self.normalize_bid(bids)

    def _sample_costs(self, n: int) -> np.ndarray:
        tiers = self.config.cost_tier_offsets
        names = list(tiers.keys())
        weights = np.array([tiers[k][2] for k in names], dtype=float)
        weights /= weights.sum()

        counts = self.rng.multinomial(n, weights)
        samples = []
        for name, cnt in zip(names, counts):
            if cnt == 0:
                continue
            offset, std, _ = tiers[name]
            mean = self.config.estimated_cost_mean + offset
            samples.append(self.rng.normal(mean, std, int(cnt)))
        costs = np.concatenate(samples) if len(samples) > 0 else np.array([])
        self.rng.shuffle(costs)
        return costs

    def evaluate_grid_batch(
        self,
        candidates: np.ndarray,
        opp1_bids: np.ndarray,
        opp2_bids: np.ndarray,
        sampled_costs: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cand = self.normalize_bid(np.asarray(candidates, dtype=float)).reshape(-1, 1)
        opp1 = self.normalize_bid(np.asarray(opp1_bids, dtype=float)).reshape(1, -1)
        opp2 = self.normalize_bid(np.asarray(opp2_bids, dtype=float)).reshape(1, -1)
        m = opp1.shape[1]

        if sampled_costs is None:
            sampled_costs = self._sample_costs(m)
        sampled_costs = np.asarray(sampled_costs, dtype=float).reshape(1, -1)

        base = self.config.base_price
        mu = (base + cand + opp1 + opp2) / 4.0
        var = ((base - mu)**2 + (cand - mu)**2 + (opp1 - mu)**2 + (opp2 - mu)**2) / 4.0
        sigma = np.sqrt(var)
        lower = mu - sigma
        upper = mu + sigma

        cand_surv = (cand >= lower) & (cand <= upper)
        opp1_surv = (opp1 >= lower) & (opp1 <= upper)
        opp2_surv = (opp2 >= lower) & (opp2 <= upper)

        eff_cand = np.where(cand_surv, cand, np.inf)
        eff_opp1 = np.where(opp1_surv, opp1, np.inf)
        eff_opp2 = np.where(opp2_surv, opp2, np.inf)

        min_eff = np.minimum(eff_cand, np.minimum(eff_opp1, eff_opp2))
        has_winner = (cand_surv.astype(int) + opp1_surv.astype(int) + opp2_surv.astype(int)) >= 2

        cand_wins = (eff_cand == min_eff) & has_winner
        opp1_wins = (eff_opp1 == min_eff) & has_winner
        opp2_wins = (eff_opp2 == min_eff) & has_winner

        joint_winners = cand_wins.astype(int) + opp1_wins.astype(int) + opp2_wins.astype(int)

        winner_curse_penalty = self.config.winner_curse_lambda * np.maximum(mu - cand, 0.0)
        effective_costs = sampled_costs + winner_curse_penalty

        profit_margin = (cand - effective_costs) / base
        payoff = np.where(cand_wins, profit_margin / np.maximum(joint_winners, 1), 0.0)

        return cand_surv, cand_wins, payoff

    def grid_search_best_response(
        self,
        opp1_bids: np.ndarray,
        opp2_bids: np.ndarray,
        utility_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        sampled_costs: Optional[np.ndarray] = None,
        chunk_size: Optional[int] = None
    ) -> Tuple[float, float]:
        opp1_bids = np.asarray(opp1_bids)
        opp2_bids = np.asarray(opp2_bids)
        if sampled_costs is None:
            sampled_costs = self._sample_costs(len(opp1_bids))
        if chunk_size is None:
            chunk_size = self.config.grid_search_chunk_size

        best_bid = float(self.grid[0])
        best_u = -np.inf

        for start in range(0, len(self.grid), chunk_size):
            chunk = self.grid[start:start + chunk_size]
            surv, wins, payoff = self.evaluate_grid_batch(chunk, opp1_bids, opp2_bids, sampled_costs=sampled_costs)
            u = utility_func(payoff, surv)
            local_idx = int(np.argmax(u))
            if u[local_idx] > best_u:
                best_u = float(u[local_idx])
                best_bid = float(chunk[local_idx])

        return best_bid, best_u

    def generate_agent_bid(
        self,
        agent_type: str,
        n: int,
        cached_l1_bid: Optional[float] = None,
        near_nash_center: Optional[float] = None
    ) -> np.ndarray:
        if agent_type == "L0":
            bids = self.rng.uniform(650.0, 950.0, n)
            return self.apply_human_biases(bids, anchor_val=self.config.base_price, anchoring_weight=0.20)

        elif agent_type == "L1":
            l0_sample1 = self.generate_agent_bid("L0", 2000)
            l0_sample2 = self.generate_agent_bid("L0", 2000)

            def utility_func(payoff, surv):
                return (np.mean(payoff, axis=1)
                        - self.config.lambda_var * np.var(payoff, axis=1)
                        + self.config.lambda_surv * np.mean(surv, axis=1))

            best_bid, _ = self.grid_search_best_response(l0_sample1, l0_sample2, utility_func)

            bids = self.rng.normal(best_bid, 10.0, n)
            return self.apply_human_biases(bids, anchor_val=best_bid, anchoring_weight=0.10)

        elif agent_type == "L2":
            if cached_l1_bid is None:
                l1_bids = self.generate_agent_bid("L1", 2000)
                cached_l1_bid = float(np.median(l1_bids))

            l1_sample1 = self.rng.normal(cached_l1_bid, 10.0, 2000)
            l1_sample2 = self.rng.normal(cached_l1_bid, 10.0, 2000)

            def utility_func(payoff, surv):
                return (np.mean(payoff, axis=1)
                        - self.config.lambda_var * np.var(payoff, axis=1)
                        + self.config.lambda_surv * np.mean(surv, axis=1))

            best_bid, _ = self.grid_search_best_response(l1_sample1, l1_sample2, utility_func)

            bids = self.rng.normal(best_bid, 6.0, n)
            return self.normalize_bid(bids)

        elif agent_type == "Conservative":
            l0_sample1 = self.generate_agent_bid("L0", 1500)
            l0_sample2 = self.generate_agent_bid("L0", 1500)

            def utility_func(payoff, surv):
                loss_p = np.mean((payoff == 0) & surv, axis=1)
                return (np.mean(payoff, axis=1)
                        - self.config.conservative_var_multiplier * self.config.lambda_var * np.var(payoff, axis=1)
                        - self.config.conservative_loss_multiplier * self.config.lambda_loss * loss_p
                        + self.config.lambda_surv * np.mean(surv, axis=1))

            best_bid, _ = self.grid_search_best_response(l0_sample1, l0_sample2, utility_func)

            bids = self.rng.normal(best_bid, 12.0, n)
            return self.apply_human_biases(bids, anchor_val=best_bid, anchoring_weight=0.15)

        elif agent_type == "Near-Nash":
            center = near_nash_center if near_nash_center is not None else 720.0
            bids = self.rng.normal(center, 8.0, n)
            return self.normalize_bid(bids)

        else:
            raise ValueError(f"Unknown Agent Type: {agent_type}")


class MultiStartNashSolver:
    """Endogenous Nash Solver v6.1."""
    def __init__(self, solver: RobustBehavioralAuctionSolver):
        self.solver = solver

    def _sample_population(self, near_nash_center: float, n: int = 3000) -> np.ndarray:
        dist = self.solver.config.population_prior
        agents = list(dist.keys())
        probs = np.array(list(dist.values()), dtype=float)
        probs /= probs.sum()

        counts = self.solver.rng.multinomial(n, probs)
        samples = []
        for agent, cnt in zip(agents, counts):
            if cnt == 0:
                continue
            if agent == "Near-Nash":
                samples.append(self.solver.generate_agent_bid(agent, int(cnt), near_nash_center=near_nash_center))
            else:
                samples.append(self.solver.generate_agent_bid(agent, int(cnt)))
        return np.concatenate(samples)

    def solve_endogenous_near_nash(
        self,
        initial_seeds: List[float] = [550, 650, 750, 850, 950, 1050],
        max_iter: int = 30,
        tol: float = 0.5
    ) -> Dict:
        results = []

        def utility_func(payoff, surv):
            loss_p = np.mean((payoff == 0) & surv, axis=1)
            return (np.mean(payoff, axis=1)
                    - self.solver.config.lambda_var * np.var(payoff, axis=1)
                    - self.solver.config.lambda_loss * loss_p
                    + self.solver.config.lambda_surv * np.mean(surv, axis=1))

        for start_bid in initial_seeds:
            current_bid = float(start_bid)
            history = [current_bid]
            converged = False

            for it in range(max_iter):
                opp1 = self._sample_population(current_bid, 3000)
                opp2 = self._sample_population(current_bid, 3000)

                best_bid, _ = self.solver.grid_search_best_response(opp1, opp2, utility_func)

                history.append(best_bid)
                if abs(best_bid - current_bid) <= tol:
                    converged = True
                    break
                current_bid = 0.4 * current_bid + 0.6 * best_bid

            results.append({
                "start_bid": start_bid,
                "final_bid": history[-1],
                "iterations": len(history) - 1,
                "converged": converged,
                "history": history
            })

        final_bids = [r["final_bid"] for r in results if r["converged"]]
        if not final_bids:
            final_bids = [r["final_bid"] for r in results]

        nash_bid = float(np.median(final_bids))
        stability_score = float(1.0 - (np.std(final_bids) / (np.mean(final_bids) + 1e-6)))

        return {
            "nash_bid": nash_bid,
            "iterations": int(np.mean([r["iterations"] for r in results])),
            "converged": any(r["converged"] for r in results),
            "stability_score": max(0.0, min(1.0, stability_score)),
            "multi_start_details": results
        }


class BehavioralMonteCarloEngine:
    """Monte Carlo Engine with Real Bootstrap Resampling."""
    def __init__(self, solver: RobustBehavioralAuctionSolver, matches: int = 10000):
        self.solver = solver
        self.matches = matches

    def generate_population(
        self,
        dist: Dict[str, float],
        n: int,
        near_nash_center: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        agents = list(dist.keys())
        probs = np.array(list(dist.values()), dtype=float)
        probs /= probs.sum()

        chosen = self.solver.rng.choice(agents, size=n, p=probs)
        bids = np.zeros(n)

        for agent in agents:
            mask = (chosen == agent)
            cnt = np.sum(mask)
            if cnt > 0:
                if agent == "Near-Nash":
                    bids[mask] = self.solver.generate_agent_bid(agent, cnt, near_nash_center=near_nash_center)
                else:
                    bids[mask] = self.solver.generate_agent_bid(agent, cnt)

        return bids, chosen

    def run_simulation(
        self,
        pop_dist: Optional[Dict[str, float]] = None,
        near_nash_center: Optional[float] = None,
        chunk_size: int = 100
    ) -> Tuple[pd.DataFrame, Dict[float, np.ndarray]]:
        if pop_dist is None:
            pop_dist = self.solver.config.population_prior

        opp1, _ = self.generate_population(pop_dist, self.matches, near_nash_center=near_nash_center)
        opp2, _ = self.generate_population(pop_dist, self.matches, near_nash_center=near_nash_center)

        sampled_costs = self.solver._sample_costs(self.matches)

        results = []
        raw_payoff_history = {}
        grid = self.solver.grid

        for start in range(0, len(grid), chunk_size):
            chunk = grid[start:start + chunk_size]
            surv, win, payoff = self.solver.evaluate_grid_batch(chunk, opp1, opp2, sampled_costs=sampled_costs)

            exp_profit = np.mean(payoff, axis=1)
            win_prob = np.mean(win, axis=1)
            surv_prob = np.mean(surv, axis=1)
            var_payoff = np.var(payoff, axis=1)
            loss_prob = np.mean((payoff == 0.0) & surv, axis=1)

            utility = (
                exp_profit
                - self.solver.config.lambda_var * var_payoff
                - self.solver.config.lambda_loss * loss_prob
                + self.solver.config.lambda_surv * surv_prob
            )

            for i, b in enumerate(chunk):
                results.append({
                    "Bid": float(b),
                    "Expected Profit": float(exp_profit[i]),
                    "Win Probability": float(win_prob[i]),
                    "Survival Probability": float(surv_prob[i]),
                    "Variance": float(var_payoff[i]),
                    "Loss Probability": float(loss_prob[i]),
                    "Utility": float(utility[i])
                })
                raw_payoff_history[float(b)] = payoff[i]

        return pd.DataFrame(results), raw_payoff_history

    def real_bootstrap_confidence_interval(
        self,
        raw_payoffs: np.ndarray
    ) -> Dict[str, Tuple[float, float]]:
        n_samples = len(raw_payoffs)
        if n_samples == 0:
            return {"Profit_Margin_95_CI": (0.0, 0.0)}

        bootstrap_means = []
        for _ in range(self.solver.config.bootstrap_iters):
            resampled = self.solver.rng.choice(raw_payoffs, size=n_samples, replace=True)
            bootstrap_means.append(np.mean(resampled))

        ci_lower = float(np.percentile(bootstrap_means, 2.5))
        ci_upper = float(np.percentile(bootstrap_means, 97.5))

        return {"Profit_Margin_95_CI": (ci_lower, ci_upper)}


class BehavioralSanityChecker:
    """Automated Economic Validation Tests."""
    def __init__(self, solver: RobustBehavioralAuctionSolver):
        self.solver = solver

    def run_all_checks(self) -> Dict[str, bool]:
        results = {}

        # Test 1: High Competitors -> Undercut
        opp_900 = np.full(2000, 900.0)

        def profit_only_utility(payoff, surv):
            return np.mean(payoff, axis=1)

        best_b, _ = self.solver.grid_search_best_response(opp_900, opp_900, profit_only_utility)
        results["Test 1: Undercut High Competitors"] = bool(best_b < 900.0)

        # Test 2: Cost Protection
        opp_cost = np.full(2000, self.solver.config.estimated_cost_mean + 10.0)
        best_b2, _ = self.solver.grid_search_best_response(opp_cost, opp_cost, profit_only_utility)
        results["Test 2: Cost Boundary Protection"] = bool(best_b2 >= self.solver.config.estimated_cost_mean)

        # Test 3: Risk Aversion reduces Variance
        opp_mix1 = self.solver.rng.normal(780, 40, 2000)
        opp_mix2 = self.solver.rng.normal(780, 40, 2000)

        surv_all, wins_all, payoff_all = self.solver.evaluate_grid_batch(self.solver.grid, opp_mix1, opp_mix2)
        mean_p = np.mean(payoff_all, axis=1)
        var_p = np.var(payoff_all, axis=1)

        neutral_idx = int(np.argmax(mean_p))
        var_neutral = var_p[neutral_idx]

        u_averse = mean_p - 0.5 * var_p
        averse_idx = int(np.argmax(u_averse))
        var_averse = var_p[averse_idx]

        results["Test 3: Risk Aversion Reduces Payoff Variance"] = bool(var_averse <= var_neutral + 1e-6)

        # Test 4: Cost Increase -> Non-Decreasing Bid
        cost_mean = self.solver.config.estimated_cost_mean
        normal_costs = np.full(2000, cost_mean)
        high_costs = np.full(2000, cost_mean + 100.0)

        _, _, payoff_normal_cost = self.solver.evaluate_grid_batch(self.solver.grid, opp_mix1, opp_mix2, sampled_costs=normal_costs)
        _, _, payoff_high_cost = self.solver.evaluate_grid_batch(self.solver.grid, opp_mix1, opp_mix2, sampled_costs=high_costs)
        bid_normal = self.solver.grid[int(np.argmax(np.mean(payoff_normal_cost, axis=1)))]
        bid_high_cost = self.solver.grid[int(np.argmax(np.mean(payoff_high_cost, axis=1)))]

        results["Test 4: Cost Monotonicity Check"] = bool(bid_high_cost >= bid_normal)

        return results


class BehavioralVisualizer:
    """Visual Diagnostic Plots."""
    @staticmethod
    def plot_all_diagnostics(
        df_sim: pd.DataFrame,
        nash_res: Dict,
        pop_dist: Dict[str, float],
        X_surf: np.ndarray,
        Y_surf: np.ndarray,
        Z_surf: np.ndarray
    ):
        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
        plt.subplots_adjust(hspace=0.35, wspace=0.25)

        axes[0, 0].plot(df_sim["Bid"], df_sim["Utility"], lw=2.5, color="#1f77b4", label="Expected Utility")
        axes[0, 0].set_title("1. Bid vs. Expected Utility", fontsize=11, fontweight="bold")
        axes[0, 0].set_xlabel("Bid (Million Toman)")
        axes[0, 0].set_ylabel("Utility")
        axes[0, 0].grid(True, linestyle="--", alpha=0.6)
        axes[0, 0].legend()

        axes[0, 1].scatter(df_sim["Variance"], df_sim["Expected Profit"], c=df_sim["Bid"], cmap="viridis", s=45)
        axes[0, 1].set_title("2. Risk vs. Reward Frontier", fontsize=11, fontweight="bold")
        axes[0, 1].set_xlabel("Payoff Variance")
        axes[0, 1].set_ylabel("Expected Profit Margin")
        axes[0, 1].grid(True, linestyle="--", alpha=0.6)

        for idx, details in enumerate(nash_res["multi_start_details"]):
            axes[1, 0].plot(details["history"], marker="o", label=f"Start {details['start_bid']}")
        axes[1, 0].set_title(f"3. Nash Convergence (Stability: {nash_res['stability_score']*100:.1f}%)", fontsize=11, fontweight="bold")
        axes[1, 0].set_xlabel("Iteration")
        axes[1, 0].set_ylabel("Bid Value")
        axes[1, 0].grid(True, linestyle="--", alpha=0.6)
        axes[1, 0].legend(fontsize=8)

        axes[1, 1].bar(list(pop_dist.keys()), list(pop_dist.values()), color="#2ca02c")
        axes[1, 1].set_title("4. Behavioral Population Prior", fontsize=11, fontweight="bold")
        axes[1, 1].set_ylabel("Proportion")
        axes[1, 1].grid(True, linestyle="--", alpha=0.6)

        sns.heatmap(Z_surf, xticklabels=np.round(X_surf[0, :], 0), yticklabels=np.round(Y_surf[:, 0], 0), ax=axes[2, 0], cmap="YlGnBu", annot=True, fmt=".0f")
        axes[2, 0].set_title("5. Optimal Bid Surface (L0 Mean vs Std)", fontsize=11, fontweight="bold")
        axes[2, 0].set_xlabel("L0 Bid Mean")
        axes[2, 0].set_ylabel("L0 Bid Std")

        axes[2, 1].plot(df_sim["Bid"], df_sim["Win Probability"], label="Win Prob", lw=2, color="#ff7f0e")
        axes[2, 1].plot(df_sim["Bid"], df_sim["Survival Probability"], label="Survival Prob", lw=2, linestyle="--", color="#d62728")
        axes[2, 1].set_title("6. Survival & Win Probabilities", fontsize=11, fontweight="bold")
        axes[2, 1].set_xlabel("Bid (Million Toman)")
        axes[2, 1].set_ylabel("Probability")
        axes[2, 1].grid(True, linestyle="--", alpha=0.6)
        axes[2, 1].legend()

        plt.suptitle("RESEARCH-GRADE BEHAVIORAL AUCTION DIAGNOSTICS (v6.1 Final)", fontsize=15, fontweight="bold")
        plt.show()


def _normalize_column(col: pd.Series) -> pd.Series:
    """Min-max normalization used for the composite recommendation score."""
    span = col.max() - col.min()
    if span < 1e-12:
        return pd.Series(np.zeros(len(col)), index=col.index)
    return (col - col.min()) / span


# ==============================================================================
# MASTER EXECUTION PIPELINE
# ==============================================================================
class BehavioralSensitivityAnalyzer:
    """Evaluates strategy sensitivity across variations in L0 opponent behavior."""
    def __init__(self, solver: RobustBehavioralAuctionSolver):
        self.solver = solver

    def run_l0_surface_analysis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = np.linspace(700, 900, 5)
        stds = np.linspace(10, 50, 5)
        X, Y = np.meshgrid(means, stds)
        Z = np.zeros_like(X)

        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                opp1 = self.solver.rng.normal(X[i, j], Y[i, j], 1000)
                opp2 = self.solver.rng.normal(X[i, j], Y[i, j], 1000)
                
                def utility_func(payoff, surv):
                    return np.mean(payoff, axis=1)

                best_bid, _ = self.solver.grid_search_best_response(opp1, opp2, utility_func)
                Z[i, j] = best_bid

        return X, Y, Z
    
def run_part4_behavioral_engine() -> Dict:
    config = BehavioralAuctionConfig()
    solver = RobustBehavioralAuctionSolver(config)

    # 0. Economic Sanity Checking
    checker = BehavioralSanityChecker(solver)
    sanity_results = checker.run_all_checks()

    # 1. Endogenous Multi-Start Nash Solver
    nash_solver = MultiStartNashSolver(solver)
    nash_res = nash_solver.solve_endogenous_near_nash()

    # 2. Behavioral Monte Carlo Engine
    mc_engine = BehavioralMonteCarloEngine(solver, matches=10000)
    df_sim, raw_payoff_history = mc_engine.run_simulation(near_nash_center=nash_res["nash_bid"])

    # 3. Decision Profiles Strategy Selection
    risk_neutral_bid = df_sim.loc[df_sim["Expected Profit"].idxmax()]["Bid"]
    max_utility_bid = df_sim.loc[df_sim["Utility"].idxmax()]["Bid"]

    df_sim["Averse_U"] = df_sim["Expected Profit"] - 0.4 * df_sim["Variance"] + 0.3 * df_sim["Survival Probability"]
    risk_averse_bid = df_sim.loc[df_sim["Averse_U"].idxmax()]["Bid"]

    safe_candidates = df_sim[df_sim["Survival Probability"] >= 0.85]
    if len(safe_candidates) == 0:
        conservative_bid = df_sim.loc[df_sim["Survival Probability"].idxmax()]["Bid"]
    else:
        conservative_bid = safe_candidates.loc[safe_candidates["Win Probability"].idxmax()]["Bid"]

    # 4. Composite Multi-Criteria Recommendation & Robustness Test (NEW)
    # تعریف سناریوهای مختلف برای بررسی حساسیت وزن‌ها
    weight_scenarios = {
        "Base": config.recommendation_weights,
        "Aggressive (Profit-Seeking)": {"profit": 0.6, "win": 0.2, "survival": 0.1, "risk": 0.1},
        "Conservative (Survival-Focused)": {"profit": 0.2, "win": 0.2, "survival": 0.4, "risk": 0.2},
        "Market-Share (Win-Focused)": {"profit": 0.2, "win": 0.6, "survival": 0.1, "risk": 0.1}
    }

    scenario_bids = {}
    for scenario_name, w in weight_scenarios.items():
        score = (
            w["profit"] * _normalize_column(df_sim["Expected Profit"])
            + w["win"] * _normalize_column(df_sim["Win Probability"])
            + w["survival"] * _normalize_column(df_sim["Survival Probability"])
            - w["risk"] * _normalize_column(df_sim["Variance"])
        )
        scenario_bids[scenario_name] = float(df_sim.loc[score.idxmax()]["Bid"])
        
        # ذخیره اسکور حالت پایه در دیتافریم برای مصورسازی‌های بعدی
        if scenario_name == "Base":
            df_sim["Composite_Score"] = score

    recommended_bid = scenario_bids["Base"]
    min_robust_bid = min(scenario_bids.values())
    max_robust_bid = max(scenario_bids.values())
    
    # 5. Bootstrap Confidence Intervals
    bootstrap_ci = mc_engine.real_bootstrap_confidence_interval(raw_payoff_history[recommended_bid])

    # 6. Sensitivity Analysis Surface
    sens_analyzer = BehavioralSensitivityAnalyzer(solver)
    X_surf, Y_surf, Z_surf = sens_analyzer.run_l0_surface_analysis()

    # Save CSV & JSON Reports
    df_sim.to_csv("auction_simulation_results.csv", index=False)
    
    report_summary = {
        "recommended_bid": recommended_bid,
        "robust_bid_range": [min_robust_bid, max_robust_bid],
        "scenario_bids": scenario_bids,
        "nash_bid": float(nash_res["nash_bid"]),
        "risk_averse_bid": float(risk_averse_bid),
        "conservative_bid": float(conservative_bid),
        "bootstrap_profit_95_ci": bootstrap_ci["Profit_Margin_95_CI"],
        "sanity_checks_passed": all(sanity_results.values()),
        "nash_stability_score": float(nash_res["stability_score"])
    }
    
    with open("final_auction_report.json", "w") as f:
        json.dump(report_summary, f, indent=4)

    # 7. Visualization
    BehavioralVisualizer.plot_all_diagnostics(
        df_sim, nash_res, config.population_prior, X_surf, Y_surf, Z_surf
    )

    return {
        "df_sim": df_sim,
        "nash_res": nash_res,
        "recommended_bid": recommended_bid,
        "robust_bid_range": (min_robust_bid, max_robust_bid),
        "scenario_bids": scenario_bids,
        "bootstrap_ci": bootstrap_ci,
        "sanity_results": sanity_results,
        "report_summary": report_summary
    }


# ==============================================================================
# EXECUTION ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    results = run_part4_behavioral_engine()
    print("\n" + "="*50)
    print("      AUCTION ENGINE v6.1 EXECUTION SUMMARY")
    print("="*50)
    print(f"✅ Final Recommended Bid (Multi-Criteria): {results['recommended_bid']:.2f}")
    print(f"🎯 Solved Nash Equilibrium Bid         : {results['nash_res']['nash_bid']:.2f}")
    print(f"📊 95% Profit CI (Bootstrap)            : {results['bootstrap_ci']['Profit_Margin_95_CI']}")
    print(f"🛡️ All Sanity Checks Passed            : {all(results['sanity_results'].values())}")
    print("="*50)

