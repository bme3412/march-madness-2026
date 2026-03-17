"""
Explainability engine for March Madness bracket predictions.

Provides per-matchup explanations including:
- Individual model probabilities and disagreement
- Conviction levels (LOCK, HIGH, MEDIUM, LOW, SPLIT)
- SHAP-based feature attribution
- Historical analogues

Outputs to CSV, JSON, and supports interactive notebook exploration.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import json
import numpy as np
import pandas as pd

from analogues import HistoricalAnalogueIndex, AnalogueResult


@dataclass
class MatchupExplanation:
    """Container for all explainability data for a single matchup."""
    game_id: str
    team_a: int
    team_b: int
    team_a_name: str
    team_b_name: str
    team_a_seed: int
    team_b_seed: int
    ensemble_prob: float
    model_probs: dict[str, float]  # {lr: 0.78, xgb: 0.83, lgbm: 0.82}
    conviction: str  # "LOCK", "HIGH", "MEDIUM", "LOW", "SPLIT"
    disagreement: float  # std dev of model probs
    top_features: list[dict] = field(default_factory=list)  # [{name, value, impact}, ...]
    shap_values: Optional[np.ndarray] = None  # Full SHAP vector
    analogues: list[dict] = field(default_factory=list)  # From HistoricalAnalogueIndex
    analogue_stats: dict = field(default_factory=dict)  # Summary stats


class ExplainabilityEngine:
    """
    Generates explanations for matchup predictions.

    Combines individual model outputs, SHAP values, and historical analogues
    to provide comprehensive per-matchup explainability.

    Usage:
        engine = ExplainabilityEngine(
            models={"lr": lr_model, "xgb": xgb_model, "lgbm": lgbm_model},
            weights={"lr": 0.36, "xgb": 0.32, "lgbm": 0.32},
            feature_cols=feature_cols,
            historical_matchups=matchup_df,
            teams_df=teams,
        )
        explanations = engine.explain_all(pred_df)
        explanations_to_csv(explanations, teams, "output/predictions_explained.csv")
        explanations_to_json(explanations, "output/explainability.json")
    """

    def __init__(
        self,
        models: dict[str, Any],
        weights: dict[str, float],
        feature_cols: list[str],
        historical_matchups: pd.DataFrame,
        teams_df: pd.DataFrame,
    ):
        """
        Initialize the explainability engine.

        Args:
            models: Dict of model name -> fitted model (e.g., {"lr": lr_model, ...})
            weights: Dict of model name -> ensemble weight (should sum to 1)
            feature_cols: List of feature column names used by models
            historical_matchups: Historical tournament games with features
            teams_df: Teams DataFrame with TeamID and TeamName columns
        """
        self.models = models
        self.weights = weights
        self.feature_cols = feature_cols
        self.teams_df = teams_df
        self.team_names = teams_df.set_index("TeamID")["TeamName"].to_dict()

        # Build historical analogue index
        self.analogue_index = HistoricalAnalogueIndex()
        # Use XGBoost if available for retrospective probs
        retro_model = models.get("xgb") or models.get("lgbm") or list(models.values())[0]
        self.analogue_index.build(
            matchup_df=historical_matchups,
            teams_df=teams_df,
            trained_model=retro_model,
            feature_cols=feature_cols,
        )

        # Initialize SHAP explainers for tree models
        self.shap_explainers = {}
        self._init_shap_explainers()

    def _init_shap_explainers(self):
        """Initialize SHAP TreeExplainers for XGBoost and LightGBM."""
        try:
            import shap
            for name in ["xgb", "lgbm"]:
                if name in self.models:
                    try:
                        self.shap_explainers[name] = shap.TreeExplainer(self.models[name])
                    except Exception as e:
                        print(f"  Warning: Could not create SHAP explainer for {name}: {e}")
        except ImportError:
            print("  Warning: SHAP not installed. Feature attribution will be limited.")
            print("  Install with: pip install shap")

    def compute_disagreement(self, probs: dict[str, float]) -> tuple[float, str]:
        """
        Compute model disagreement and conviction level.

        Args:
            probs: Dict of model name -> probability

        Returns:
            (disagreement_std, conviction_level)
        """
        values = list(probs.values())
        std = float(np.std(values))
        mean = float(np.mean(values))

        # Conviction based on ensemble confidence + model agreement
        if std < 0.03 and (mean > 0.85 or mean < 0.15):
            conviction = "LOCK"
        elif std < 0.05 and (mean > 0.75 or mean < 0.25):
            conviction = "HIGH"
        elif std < 0.08:
            conviction = "MEDIUM"
        elif std < 0.12:
            conviction = "LOW"
        else:
            conviction = "SPLIT"

        return std, conviction

    def get_global_feature_importances(self) -> dict[str, dict[str, float]]:
        """
        Extract global feature importances from tree models.

        Returns:
            Dict of model name -> {feature: importance}
        """
        importances = {}
        for name in ["xgb", "lgbm"]:
            if name in self.models:
                model = self.models[name]
                if hasattr(model, "feature_importances_"):
                    imp = model.feature_importances_
                    importances[name] = {
                        f: float(imp[i])
                        for i, f in enumerate(self.feature_cols)
                        if i < len(imp)
                    }
        return importances

    def compute_shap_values(self, X: np.ndarray, model_name: str = "xgb") -> Optional[np.ndarray]:
        """
        Compute SHAP values for given inputs.

        Args:
            X: Feature matrix (n_samples, n_features)
            model_name: Which model's explainer to use

        Returns:
            SHAP values array or None if unavailable
        """
        if model_name not in self.shap_explainers:
            return None
        try:
            shap_values = self.shap_explainers[model_name].shap_values(X)
            # Handle binary classification output format
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Take positive class
            return shap_values
        except Exception as e:
            print(f"  Warning: SHAP computation failed: {e}")
            return None

    def explain_matchup(
        self,
        X: np.ndarray,
        team_a: int,
        team_b: int,
        seed_a: int,
        seed_b: int,
        game_id: str = "",
        row: Optional[pd.Series] = None,
        top_n_features: int = 5,
        n_analogues: int = 5,
    ) -> MatchupExplanation:
        """
        Generate full explanation for a single matchup.

        Args:
            X: Feature vector for this matchup
            team_a: TeamID of team A
            team_b: TeamID of team B
            seed_a: Seed number of team A
            seed_b: Seed number of team B
            game_id: Optional identifier for the game
            row: Optional DataFrame row for analogue lookup
            top_n_features: Number of top features to include
            n_analogues: Number of historical analogues to find

        Returns:
            MatchupExplanation with full details
        """
        X_2d = X.reshape(1, -1)

        # Get individual model probabilities
        model_probs = {}
        for name, model in self.models.items():
            prob = model.predict_proba(X_2d)[0, 1]
            model_probs[name] = float(prob)

        # Ensemble probability
        ensemble_prob = sum(
            self.weights.get(name, 1 / len(self.models)) * prob
            for name, prob in model_probs.items()
        )

        # Disagreement and conviction
        disagreement, conviction = self.compute_disagreement(model_probs)

        # SHAP values (use XGB as primary explainer)
        shap_values = None
        top_features = []
        shap_model = "xgb" if "xgb" in self.shap_explainers else (
            "lgbm" if "lgbm" in self.shap_explainers else None
        )

        if shap_model:
            shap_values = self.compute_shap_values(X_2d, shap_model)
            if shap_values is not None:
                shap_vec = shap_values[0] if shap_values.ndim > 1 else shap_values
                # Top features by absolute SHAP impact
                feature_impacts = list(zip(self.feature_cols, X, shap_vec))
                feature_impacts.sort(key=lambda x: abs(x[2]), reverse=True)

                for name, value, impact in feature_impacts[:top_n_features]:
                    top_features.append({
                        "name": name,
                        "value": float(value) if not np.isnan(value) else 0.0,
                        "impact": float(impact),
                    })

        # Historical analogues
        analogues = []
        analogue_stats = {}
        if row is not None:
            analogue_results = self.analogue_index.find_analogues_from_row(row, k=n_analogues)
            analogues = self.analogue_index.to_dict_list(analogue_results)
            analogue_stats = self.analogue_index.get_summary_stats(analogue_results)

        return MatchupExplanation(
            game_id=game_id or f"{team_a}_{team_b}",
            team_a=team_a,
            team_b=team_b,
            team_a_name=self.team_names.get(team_a, f"Team {team_a}"),
            team_b_name=self.team_names.get(team_b, f"Team {team_b}"),
            team_a_seed=seed_a,
            team_b_seed=seed_b,
            ensemble_prob=ensemble_prob,
            model_probs=model_probs,
            conviction=conviction,
            disagreement=disagreement,
            top_features=top_features,
            shap_values=shap_values[0] if shap_values is not None else None,
            analogues=analogues,
            analogue_stats=analogue_stats,
        )

    def explain_all(
        self,
        pred_df: pd.DataFrame,
        progress: bool = True,
        top_n_features: int = 5,
        n_analogues: int = 5,
    ) -> list[MatchupExplanation]:
        """
        Generate explanations for all matchups in prediction DataFrame.

        Args:
            pred_df: DataFrame with TeamA, TeamB, and feature columns
            progress: Whether to print progress
            top_n_features: Number of top features per matchup
            n_analogues: Number of historical analogues per matchup

        Returns:
            List of MatchupExplanation for each row
        """
        explanations = []
        X = np.nan_to_num(pred_df[self.feature_cols].values, nan=0.0)

        for i, (idx, row) in enumerate(pred_df.iterrows()):
            if progress and (i + 1) % 500 == 0:
                print(f"  Explaining matchup {i + 1}/{len(pred_df)}...")

            team_a = int(row["TeamA"])
            team_b = int(row["TeamB"])
            seed_a = int(row.get("A_Seed", 8)) if pd.notna(row.get("A_Seed")) else 8
            seed_b = int(row.get("B_Seed", 8)) if pd.notna(row.get("B_Seed")) else 8

            explanation = self.explain_matchup(
                X[i],
                team_a=team_a,
                team_b=team_b,
                seed_a=seed_a,
                seed_b=seed_b,
                row=row,
                top_n_features=top_n_features,
                n_analogues=n_analogues,
            )
            explanations.append(explanation)

        if progress:
            print(f"  Explained {len(explanations)} matchups")

        return explanations


def explanations_to_csv(
    explanations: list[MatchupExplanation],
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Convert explanations to enhanced CSV format.

    Args:
        explanations: List of MatchupExplanation
        output_path: Path to save CSV

    Returns:
        DataFrame that was saved
    """
    rows = []
    for exp in explanations:
        row = {
            "TeamA": exp.team_a,
            "TeamB": exp.team_b,
            "TeamAName": exp.team_a_name,
            "TeamBName": exp.team_b_name,
            "TeamASeed": exp.team_a_seed,
            "TeamBSeed": exp.team_b_seed,
            "Prob": round(exp.ensemble_prob, 4),
            "LR_Prob": round(exp.model_probs.get("lr", np.nan), 4),
            "XGB_Prob": round(exp.model_probs.get("xgb", np.nan), 4),
            "LGBM_Prob": round(exp.model_probs.get("lgbm", np.nan), 4),
            "Conviction": exp.conviction,
            "Disagreement": round(exp.disagreement, 4),
        }

        # Add top feature columns
        for i, feat in enumerate(exp.top_features[:3]):
            row[f"TopFeature{i + 1}"] = feat["name"]
            row[f"TopFeature{i + 1}_Value"] = round(feat["value"], 3)
            row[f"TopFeature{i + 1}_Impact"] = round(feat["impact"], 4)

        # Add analogue summary
        if exp.analogue_stats:
            row["Analogue_Accuracy"] = exp.analogue_stats.get("accuracy", np.nan)
            row["Analogue_UpsetRate"] = exp.analogue_stats.get("upset_rate", np.nan)

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


def _to_python_float(val):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(val, (np.floating, np.float32, np.float64)):
        return float(val)
    if isinstance(val, (np.integer, np.int32, np.int64)):
        return int(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def explanations_to_json(
    explanations: list[MatchupExplanation],
    output_path: str | Path,
) -> dict:
    """
    Convert explanations to JSON for bracket-app consumption.

    Args:
        explanations: List of MatchupExplanation
        output_path: Path to save JSON

    Returns:
        Dict that was saved
    """
    games = []
    for exp in explanations:
        # Convert analogues to ensure all values are JSON-serializable
        clean_analogues = []
        for ana in exp.analogues:
            clean_ana = {k: _to_python_float(v) for k, v in ana.items()}
            clean_analogues.append(clean_ana)

        # Convert analogue stats
        clean_stats = {k: _to_python_float(v) for k, v in exp.analogue_stats.items()}

        game = {
            "gameId": exp.game_id,
            "teamA": {
                "id": int(exp.team_a),
                "name": exp.team_a_name,
                "seed": int(exp.team_a_seed),
            },
            "teamB": {
                "id": int(exp.team_b),
                "name": exp.team_b_name,
                "seed": int(exp.team_b_seed),
            },
            "ensembleProb": round(float(exp.ensemble_prob), 4),
            "explainability": {
                "modelProbs": {k: round(float(v), 4) for k, v in exp.model_probs.items()},
                "conviction": exp.conviction,
                "disagreement": round(float(exp.disagreement), 4),
                "topFeatures": [
                    {
                        "name": f["name"],
                        "value": round(float(f["value"]), 3),
                        "impact": round(float(f["impact"]), 4),
                    }
                    for f in exp.top_features
                ],
                "analogues": clean_analogues,
                "analogueStats": clean_stats,
            },
        }
        games.append(game)

    output = {
        "version": "1.0",
        "generated": pd.Timestamp.now().isoformat(),
        "totalMatchups": len(games),
        "games": games,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    return output


def print_explanation(exp: MatchupExplanation) -> str:
    """
    Format a single explanation as human-readable text.

    Args:
        exp: MatchupExplanation to format

    Returns:
        Formatted string
    """
    lines = []

    # Header
    fav = exp.team_a_name if exp.ensemble_prob >= 0.5 else exp.team_b_name
    fav_seed = exp.team_a_seed if exp.ensemble_prob >= 0.5 else exp.team_b_seed
    fav_prob = max(exp.ensemble_prob, 1 - exp.ensemble_prob)

    lines.append(f"{'=' * 60}")
    lines.append(f"({exp.team_a_seed}) {exp.team_a_name} vs ({exp.team_b_seed}) {exp.team_b_name}")
    lines.append(f"{'=' * 60}")
    lines.append("")

    # Prediction
    lines.append(f"Prediction: {fav} {fav_prob:.1%} [{exp.conviction}]")
    lines.append("")

    # Model breakdown
    lines.append("Model Probabilities (P(TeamA wins)):")
    for name, prob in sorted(exp.model_probs.items()):
        lines.append(f"  {name.upper()}: {prob:.1%}")
    lines.append(f"  Ensemble: {exp.ensemble_prob:.1%}")
    lines.append(f"  Disagreement: {exp.disagreement:.1%}")
    lines.append("")

    # Top features
    if exp.top_features:
        lines.append("Top Factors:")
        for feat in exp.top_features[:5]:
            direction = "+" if feat["impact"] > 0 else ""
            lines.append(f"  {feat['name']}: {feat['value']:.2f} ({direction}{feat['impact']:.3f})")
        lines.append("")

    # Analogues
    if exp.analogues:
        lines.append("Historical Analogues:")
        for i, ana in enumerate(exp.analogues[:3], 1):
            winner = ana["teamA"] if ana["teamAWon"] else ana["teamB"]
            upset = " (UPSET)" if ana["wasUpset"] else ""
            correct = "correct" if ana["modelCorrect"] else "wrong"
            lines.append(f"  {i}. {ana['season']}: {ana['teamA']} vs {ana['teamB']}")
            lines.append(f"     {winner} won{upset} | Model: {ana['modelProb']:.0%} ({correct})")

        if exp.analogue_stats:
            lines.append("")
            lines.append(f"  Analogue accuracy: {exp.analogue_stats['accuracy']:.0%}")
            lines.append(f"  Upset rate: {exp.analogue_stats['upset_rate']:.0%}")

    return "\n".join(lines)
