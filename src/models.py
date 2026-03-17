"""
Model definitions for March Madness prediction.

Models predict P(TeamA beats TeamB) where TeamA has the lower TeamID.

Includes:
- Logistic Regression (baseline)
- XGBoost / LightGBM (gradient boosted trees)
- LSTM (sequence-based deep learning)
- Elo / Bradley-Terry rating system
"""

import numpy as np
import pandas as pd
from typing import Optional

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ─────────────────────────────────────────────────────────────
# BASELINE: Logistic Regression
# ─────────────────────────────────────────────────────────────

def build_logistic_model(C: float = 1.0) -> Pipeline:
    """Logistic regression with standard scaling.

    Surprisingly competitive baseline — seed differential alone
    predicts ~70% of tournament games correctly.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, max_iter=1000, solver="lbfgs")),
    ])


# ─────────────────────────────────────────────────────────────
# GRADIENT BOOSTED TREES
# ─────────────────────────────────────────────────────────────

def build_xgboost_model(params: Optional[dict] = None) -> "xgb.XGBClassifier":
    """XGBoost classifier tuned for tournament prediction."""
    if xgb is None:
        raise ImportError("xgboost not installed. pip install xgboost")

    default_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "use_label_encoder": False,
        "random_state": 42,
        "verbosity": 0,
    }
    if params:
        default_params.update(params)

    return xgb.XGBClassifier(**default_params)


def build_lightgbm_model(params: Optional[dict] = None) -> "lgb.LGBMClassifier":
    """LightGBM classifier — often faster than XGBoost with comparable accuracy."""
    if lgb is None:
        raise ImportError("lightgbm not installed. pip install lightgbm")

    default_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "binary",
        "metric": "binary_logloss",
        "random_state": 42,
        "verbose": -1,
    }
    if params:
        default_params.update(params)

    return lgb.LGBMClassifier(**default_params)


# ─────────────────────────────────────────────────────────────
# DEEP LEARNING: LSTM
# ─────────────────────────────────────────────────────────────

if HAS_TORCH:
    class MatchupLSTM(nn.Module):
        """LSTM that processes a team's game-by-game sequence to produce
        a team embedding, then predicts matchup outcome.

        Architecture:
        1. Each team's season game sequence → LSTM → team embedding
        2. Concatenate team A and team B embeddings
        3. MLP head → P(A beats B)
        """

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 2,
            dropout: float = 0.3,
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, 64),  # *2 for both teams
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, seq_a: torch.Tensor, seq_b: torch.Tensor) -> torch.Tensor:
            """
            Args:
                seq_a: (batch, seq_len, input_dim) — Team A's game sequence
                seq_b: (batch, seq_len, input_dim) — Team B's game sequence

            Returns:
                (batch, 1) — P(A beats B)
            """
            _, (h_a, _) = self.lstm(seq_a)  # h_a: (num_layers, batch, hidden)
            _, (h_b, _) = self.lstm(seq_b)

            # Use last layer hidden state
            emb_a = h_a[-1]  # (batch, hidden)
            emb_b = h_b[-1]

            combined = torch.cat([emb_a, emb_b], dim=1)
            return self.head(combined)

    def build_game_sequences(
        detailed_results: pd.DataFrame,
        team_id: int,
        season: int,
        max_seq_len: int = 35,
        feature_cols: Optional[list[str]] = None,
    ) -> np.ndarray:
        """Build a chronological game-by-game feature sequence for a team.

        Returns array of shape (seq_len, n_features) padded/truncated to max_seq_len.
        """
        if feature_cols is None:
            feature_cols = ["PointDiff", "FGPct", "FG3Pct", "FTPct", "OR", "DR", "TO", "Stl"]

        # Get all games for this team in this season
        wins = detailed_results[
            (detailed_results["Season"] == season) & (detailed_results["WTeamID"] == team_id)
        ].copy()
        losses = detailed_results[
            (detailed_results["Season"] == season) & (detailed_results["LTeamID"] == team_id)
        ].copy()

        # Normalize column names
        win_records = []
        for _, row in wins.iterrows():
            win_records.append({
                "DayNum": row["DayNum"],
                "PointDiff": row["WScore"] - row["LScore"],
                "FGPct": row["WFGM"] / max(row["WFGA"], 1),
                "FG3Pct": row["WFGM3"] / max(row["WFGA3"], 1),
                "FTPct": row["WFTM"] / max(row["WFTA"], 1),
                "OR": row["WOR"],
                "DR": row["WDR"],
                "TO": row["WTO"],
                "Stl": row["WStl"],
            })

        loss_records = []
        for _, row in losses.iterrows():
            loss_records.append({
                "DayNum": row["DayNum"],
                "PointDiff": row["LScore"] - row["WScore"],
                "FGPct": row["LFGM"] / max(row["LFGA"], 1),
                "FG3Pct": row["LFGM3"] / max(row["LFGA3"], 1),
                "FTPct": row["LFTM"] / max(row["LFTA"], 1),
                "OR": row["LOR"],
                "DR": row["LDR"],
                "TO": row["LTO"],
                "Stl": row["LStl"],
            })

        game_log = pd.DataFrame(win_records + loss_records).sort_values("DayNum")

        if len(game_log) == 0:
            return np.zeros((max_seq_len, len(feature_cols)))

        seq = game_log[feature_cols].values

        # Pad or truncate
        if len(seq) >= max_seq_len:
            seq = seq[-max_seq_len:]  # Take most recent games
        else:
            padding = np.zeros((max_seq_len - len(seq), len(feature_cols)))
            seq = np.vstack([padding, seq])

        return seq


# ─────────────────────────────────────────────────────────────
# ELO RATING SYSTEM
# ─────────────────────────────────────────────────────────────

class EloRating:
    """Elo rating system for college basketball.

    Maintains per-team ratings that update after each game.
    Supports season-to-season regression to mean.
    """

    def __init__(self, k_factor: float = 32, home_advantage: float = 3.5, mean_elo: float = 1500):
        self.k = k_factor
        self.home_adv = home_advantage
        self.mean_elo = mean_elo
        self.ratings: dict[int, float] = {}  # TeamID -> current Elo

    def get_rating(self, team_id: int) -> float:
        return self.ratings.get(team_id, self.mean_elo)

    def expected_win_prob(self, team_a: int, team_b: int, neutral: bool = True) -> float:
        """P(team_a beats team_b)."""
        ra = self.get_rating(team_a)
        rb = self.get_rating(team_b)
        if not neutral:
            ra += self.home_adv
        return 1.0 / (1.0 + 10 ** ((rb - ra) / 400))

    def update(self, winner: int, loser: int, margin: float = 1.0):
        """Update ratings after a game. Margin-of-victory adjustment."""
        expected_w = self.expected_win_prob(winner, loser)
        mov_multiplier = np.log(abs(margin) + 1) * (2.2 / (
            (self.get_rating(winner) - self.get_rating(loser)) * 0.001 + 2.2
        ))

        delta = self.k * mov_multiplier * (1 - expected_w)
        self.ratings[winner] = self.get_rating(winner) + delta
        self.ratings[loser] = self.get_rating(loser) - delta

    def regress_to_mean(self, factor: float = 0.33):
        """Season-to-season regression. Call between seasons."""
        for team_id in self.ratings:
            self.ratings[team_id] = (
                self.ratings[team_id] * (1 - factor) + self.mean_elo * factor
            )

    def process_season(self, results: pd.DataFrame, season: int):
        """Process all games in a season chronologically."""
        season_games = results[results["Season"] == season].sort_values("DayNum")
        for _, row in season_games.iterrows():
            margin = row["WScore"] - row["LScore"]
            self.update(row["WTeamID"], row["LTeamID"], margin)

    def build_all_ratings(self, results: pd.DataFrame) -> pd.DataFrame:
        """Process all seasons and return final ratings per team per season."""
        all_ratings = []
        for season in sorted(results["Season"].unique()):
            self.process_season(results, season)

            for team_id, rating in self.ratings.items():
                all_ratings.append({
                    "Season": season,
                    "TeamID": team_id,
                    "Elo": rating,
                })

            self.regress_to_mean()

        return pd.DataFrame(all_ratings)
