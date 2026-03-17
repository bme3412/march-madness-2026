"""
Historical analogues finder for March Madness predictions.

Finds similar past matchups to provide context for 2026 predictions,
enabling calibration insights and upset awareness.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial import KDTree


# Core feature set for similarity matching (subset of full features)
ANALOGUE_FEATURES = [
    # Tier 1 - Primary matchup characteristics
    "SeedDiff",
    "NetEffDiff",
    "WinPctDiff",
    "PointDiffDiff",
    # Tier 2 - Efficiency breakdown
    "OffEffDiff",
    "DefEffDiff",
    "eFGPctDiff",
    # Tier 3 - Round context
    "SeedSum",
    "SeedProduct",
]

# Weight multipliers by feature importance
TIER_WEIGHTS = {
    "SeedDiff": 0.8,         # Slightly downweight to avoid seed-only matching
    "NetEffDiff": 1.5,       # Strong signal - efficiency differential
    "WinPctDiff": 1.0,
    "PointDiffDiff": 1.2,
    "OffEffDiff": 1.0,
    "DefEffDiff": 1.0,
    "eFGPctDiff": 0.7,
    "SeedSum": 0.5,          # Round context
    "SeedProduct": 0.5,
}


@dataclass
class HistoricalMatchup:
    """A single historical tournament game with full context."""
    season: int
    team_a_id: int
    team_b_id: int
    team_a_name: str
    team_b_name: str
    team_a_seed: int
    team_b_seed: int
    result: int              # 1 = TeamA won, 0 = TeamB won
    winner_name: str
    loser_name: str
    was_upset: bool          # Did higher seed number (worse seed) win?


@dataclass
class AnalogueResult:
    """A historical analogue with similarity context."""
    matchup: HistoricalMatchup
    model_prob: float        # Retrospective model prediction for TeamA
    similarity: float        # 0-1 similarity score
    model_correct: bool      # Did model's favored team win?


class HistoricalAnalogueIndex:
    """
    Index of historical tournament games for similarity search.

    Finds past matchups similar to a given 2026 prediction,
    providing calibration context and upset awareness.

    Usage:
        index = HistoricalAnalogueIndex()
        index.build(matchup_df, teams_df, xgb_model, feature_cols)

        # For a 2026 prediction
        analogues = index.find_analogues(query_features, k=5)
        report = index.format_report(analogues, "Duke", "Siena", 0.94, 1, 16)
    """

    def __init__(self, features: list[str] = None):
        """Initialize the index.

        Args:
            features: Feature columns to use for similarity. Defaults to ANALOGUE_FEATURES.
        """
        self.features = features or ANALOGUE_FEATURES
        self.scaler = StandardScaler()
        self.kdtree: Optional[KDTree] = None
        self.matchups: list[HistoricalMatchup] = []
        self.feature_matrix: Optional[np.ndarray] = None
        self.model_probs: Optional[np.ndarray] = None
        self.feature_weights: Optional[np.ndarray] = None
        self._available_features: list[str] = []

    def build(
        self,
        matchup_df: pd.DataFrame,
        teams_df: pd.DataFrame,
        trained_model=None,
        feature_cols: list[str] = None,
    ):
        """
        Build the historical index from training data.

        Args:
            matchup_df: Historical matchup features (from features.py)
            teams_df: Team name lookup (TeamID -> TeamName)
            trained_model: XGBoost/LightGBM for feature weights + retrospective predictions
            feature_cols: All feature columns used for model prediction
        """
        team_names = teams_df.set_index("TeamID")["TeamName"].to_dict()

        # Build matchup records
        for _, row in matchup_df.iterrows():
            team_a, team_b = int(row["TeamA"]), int(row["TeamB"])
            seed_a = int(row.get("A_Seed", 8)) if pd.notna(row.get("A_Seed")) else 8
            seed_b = int(row.get("B_Seed", 8)) if pd.notna(row.get("B_Seed")) else 8
            result = int(row["Result"])

            winner_id = team_a if result == 1 else team_b
            loser_id = team_b if result == 1 else team_a

            # Upset = higher seed number (worse seed) won
            was_upset = (seed_a > seed_b and result == 1) or \
                        (seed_b > seed_a and result == 0)

            self.matchups.append(HistoricalMatchup(
                season=int(row["Season"]),
                team_a_id=team_a,
                team_b_id=team_b,
                team_a_name=team_names.get(team_a, f"Team {team_a}"),
                team_b_name=team_names.get(team_b, f"Team {team_b}"),
                team_a_seed=seed_a,
                team_b_seed=seed_b,
                result=result,
                winner_name=team_names.get(winner_id, f"Team {winner_id}"),
                loser_name=team_names.get(loser_id, f"Team {loser_id}"),
                was_upset=was_upset,
            ))

        # Extract and normalize features
        self._available_features = [f for f in self.features if f in matchup_df.columns]
        if not self._available_features:
            raise ValueError(f"No analogue features found in matchup_df. Available: {matchup_df.columns.tolist()}")

        raw_features = matchup_df[self._available_features].fillna(0).values
        self.feature_matrix = self.scaler.fit_transform(raw_features)

        # Get feature weights
        self.feature_weights = np.array([
            TIER_WEIGHTS.get(f, 1.0) for f in self._available_features
        ])

        # If model provided, compute retrospective predictions
        if trained_model is not None and feature_cols is not None:
            X = np.nan_to_num(matchup_df[feature_cols].values, nan=0.0)
            self.model_probs = trained_model.predict_proba(X)[:, 1]
        else:
            self.model_probs = np.full(len(self.matchups), 0.5)

        # Build KDTree for fast nearest neighbor search
        weighted_features = self.feature_matrix * np.sqrt(self.feature_weights)
        self.kdtree = KDTree(weighted_features)

    def find_analogues(
        self,
        query_features: dict[str, float],
        k: int = 5,
    ) -> list[AnalogueResult]:
        """
        Find k most similar historical matchups.

        Args:
            query_features: Dict of feature_name -> value for 2026 matchup
            k: Number of analogues to return

        Returns:
            List of AnalogueResult, sorted by similarity (descending)
        """
        if self.kdtree is None:
            raise RuntimeError("Index not built. Call build() first.")

        # Build query vector using available features
        query_vec = np.array([
            query_features.get(f, 0.0) for f in self._available_features
        ]).reshape(1, -1)

        # Normalize using fitted scaler
        query_normalized = self.scaler.transform(query_vec)
        query_weighted = query_normalized * np.sqrt(self.feature_weights)

        # Find nearest neighbors
        distances, indices = self.kdtree.query(query_weighted, k=k)
        distances = distances.flatten()
        indices = indices.flatten()

        # Build results
        results = []
        for idx, dist in zip(indices, distances):
            matchup = self.matchups[idx]
            model_prob = self.model_probs[idx]
            similarity = 1.0 / (1.0 + dist)

            # Did model correctly predict?
            model_favored_a = model_prob >= 0.5
            actual_a_won = matchup.result == 1
            model_correct = model_favored_a == actual_a_won

            results.append(AnalogueResult(
                matchup=matchup,
                model_prob=model_prob,
                similarity=similarity,
                model_correct=model_correct,
            ))

        return results

    def find_analogues_from_row(
        self,
        row: pd.Series,
        k: int = 5,
    ) -> list[AnalogueResult]:
        """
        Find analogues directly from a prediction DataFrame row.

        Args:
            row: A row from the predictions DataFrame
            k: Number of analogues to return
        """
        query_features = {f: row.get(f, 0.0) for f in self._available_features}
        return self.find_analogues(query_features, k=k)

    def format_report(
        self,
        analogues: list[AnalogueResult],
        query_team_a: str,
        query_team_b: str,
        query_prob: float,
        query_seed_a: int,
        query_seed_b: int,
    ) -> str:
        """Format analogues as human-readable report.

        Args:
            analogues: List of AnalogueResult from find_analogues()
            query_team_a: Name of TeamA in 2026 matchup
            query_team_b: Name of TeamB in 2026 matchup
            query_prob: Model's P(TeamA wins) for 2026 matchup
            query_seed_a: Seed number of TeamA
            query_seed_b: Seed number of TeamB

        Returns:
            Formatted string report
        """
        lines = []

        # Determine favorite and underdog
        if query_prob >= 0.5:
            fav, fav_seed = query_team_a, query_seed_a
            dog, dog_seed = query_team_b, query_seed_b
            fav_prob = query_prob
        else:
            fav, fav_seed = query_team_b, query_seed_b
            dog, dog_seed = query_team_a, query_seed_a
            fav_prob = 1 - query_prob

        lines.append(f"Historical Analogues for ({fav_seed}) {fav} vs ({dog_seed}) {dog}:")
        lines.append(f"Model prediction: {fav} {fav_prob:.0%}\n")

        # Each analogue
        for i, result in enumerate(analogues, 1):
            m = result.matchup

            # Determine who model favored
            if result.model_prob >= 0.5:
                model_fav = m.team_a_name
                model_fav_prob = result.model_prob
            else:
                model_fav = m.team_b_name
                model_fav_prob = 1 - result.model_prob

            outcome = f"{m.winner_name} won"
            upset_flag = " (UPSET!)" if m.was_upset else ""
            correct_flag = "correct" if result.model_correct else "wrong"

            lines.append(
                f"  {i}. {m.season}: ({m.team_a_seed}) {m.team_a_name} vs "
                f"({m.team_b_seed}) {m.team_b_name}"
            )
            lines.append(
                f"     Model: {model_fav} {model_fav_prob:.0%} | "
                f"Actual: {outcome}{upset_flag} ({correct_flag})"
            )
            lines.append(f"     Similarity: {result.similarity:.1%}")
            lines.append("")

        # Summary stats
        n_correct = sum(1 for r in analogues if r.model_correct)
        n_upsets = sum(1 for r in analogues if r.matchup.was_upset)
        avg_prob = np.mean([max(r.model_prob, 1 - r.model_prob) for r in analogues])

        lines.append("Summary:")
        lines.append(f"  Analogue accuracy: {n_correct}/{len(analogues)} "
                     f"({n_correct / len(analogues):.0%})")
        lines.append(f"  Upset rate: {n_upsets}/{len(analogues)} "
                     f"({n_upsets / len(analogues):.0%})")
        lines.append(f"  Avg model confidence: {avg_prob:.0%} vs "
                     f"query {fav_prob:.0%}")

        # Calibration warning
        if len(analogues) > 0 and n_correct / len(analogues) < fav_prob - 0.15:
            lines.append("  WARNING: Model may be overconfident for this matchup type")

        return "\n".join(lines)

    def to_dict_list(
        self,
        analogues: list[AnalogueResult],
    ) -> list[dict]:
        """Convert analogues to list of dicts for JSON serialization.

        Args:
            analogues: List of AnalogueResult

        Returns:
            List of dicts suitable for JSON output
        """
        result = []
        for r in analogues:
            m = r.matchup
            result.append({
                "season": int(m.season),
                "teamA": m.team_a_name,
                "teamB": m.team_b_name,
                "teamASeed": int(m.team_a_seed),
                "teamBSeed": int(m.team_b_seed),
                "teamAWon": bool(m.result == 1),
                "wasUpset": bool(m.was_upset),
                "modelProb": round(float(r.model_prob), 4),
                "modelCorrect": bool(r.model_correct),
                "similarity": round(float(r.similarity), 4),
            })
        return result

    def get_summary_stats(self, analogues: list[AnalogueResult]) -> dict:
        """Get summary statistics for a set of analogues.

        Args:
            analogues: List of AnalogueResult

        Returns:
            Dict with accuracy, upset_rate, avg_confidence
        """
        if not analogues:
            return {"accuracy": 0.0, "upset_rate": 0.0, "avg_confidence": 0.0}

        n_correct = sum(1 for r in analogues if r.model_correct)
        n_upsets = sum(1 for r in analogues if r.matchup.was_upset)
        avg_conf = float(np.mean([max(r.model_prob, 1 - r.model_prob) for r in analogues]))

        return {
            "accuracy": round(float(n_correct / len(analogues)), 4),
            "upset_rate": round(float(n_upsets / len(analogues)), 4),
            "avg_confidence": round(avg_conf, 4),
        }
