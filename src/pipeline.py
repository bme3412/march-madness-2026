"""
End-to-end pipeline for March Madness 2026 bracket prediction.

Usage:
    python src/pipeline.py
    python src/pipeline.py --tune          # Run with Optuna tuning
    python src/pipeline.py --pool-strategy # Include pool recommendations

Stages:
    1. Load data (Kaggle + external)
    2. Feature engineering (+ Massey ordinals)
    3. Train models with LOMO-CV (+ optional Optuna tuning)
    4. Build ensemble
    5. Generate 2026 predictions
    6. Monte Carlo bracket simulation
    7. Pool strategy recommendations
    8. Output final bracket picks
"""

import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import MarchMadnessData
from features import (
    build_matchup_features,
    compute_late_season_momentum,
    get_feature_columns,
)
from models import (
    build_logistic_model,
    build_xgboost_model,
    build_lightgbm_model,
    EloRating,
)
from validation import leave_one_march_out_cv, find_optimal_weights, evaluate_ensemble

# Optional imports for enhanced features
try:
    from massey import get_all_massey_features, load_massey_ordinals
    HAS_MASSEY = True
except ImportError:
    HAS_MASSEY = False

try:
    from tuning import tune_all_models, save_tuned_params, load_tuned_params
    HAS_TUNING = True
except ImportError:
    HAS_TUNING = False

try:
    from pool_strategy import (
        load_public_picks,
        recommend_upsets,
        print_recommendations,
    )
    HAS_POOL_STRATEGY = True
except ImportError:
    HAS_POOL_STRATEGY = False

try:
    from explainability import (
        ExplainabilityEngine,
        explanations_to_csv,
        explanations_to_json,
        print_explanation,
    )
    HAS_EXPLAINABILITY = True
except ImportError:
    HAS_EXPLAINABILITY = False


def run_pipeline(
    kaggle_dir: str = "data/kaggle",
    external_dir: str = "data/external",
    n_simulations: int = 10000,
    use_massey: bool = True,
    use_tuning: bool = False,
    tuning_trials: int = 50,
    pool_size: int = 60,
    show_pool_strategy: bool = True,
    use_explainability: bool = True,
):
    """Run the full prediction pipeline.

    Args:
        kaggle_dir: Path to Kaggle data
        external_dir: Path to external data
        n_simulations: Number of Monte Carlo simulations
        use_massey: Include Massey ordinal features
        use_tuning: Run Optuna hyperparameter tuning
        tuning_trials: Number of Optuna trials per model
        pool_size: Workplace pool size (for upset recommendations)
        show_pool_strategy: Show pool differentiation recommendations
        use_explainability: Generate per-matchup explainability outputs
    """

    print("=" * 65)
    print("🏀 MARCH MADNESS 2026 — ML BRACKET PREDICTOR")
    print("=" * 65)
    if use_tuning:
        print("   [Optuna tuning enabled]")
    if use_massey and HAS_MASSEY:
        print("   [Massey features enabled]")

    # ── Stage 1: Load Data ──────────────────────────────────────
    print("\n📂 Stage 1: Loading data...")
    data = MarchMadnessData(kaggle_dir=kaggle_dir, external_dir=external_dir)
    data.load_kaggle()
    data.load_external()

    # ── Stage 2: Feature Engineering ────────────────────────────
    print("\n🔧 Stage 2: Feature engineering...")
    team_stats = data.build_team_season_stats()
    print(f"   Team-season stats: {len(team_stats):,} rows")

    # Build Elo ratings
    print("   Building Elo ratings...")
    elo = EloRating(k_factor=32, home_advantage=3.5)
    elo_ratings = elo.build_all_ratings(data.get("regular_results"))
    team_stats = team_stats.merge(elo_ratings, on=["Season", "TeamID"], how="left")

    # Late-season momentum
    print("   Computing late-season momentum...")
    momentum = compute_late_season_momentum(data.get("regular_detailed"))
    team_stats = team_stats.merge(momentum, on=["Season", "TeamID"], how="left")

    # Massey ordinal features (optional but recommended)
    if use_massey and HAS_MASSEY:
        massey_path = Path(kaggle_dir) / "MMasseyOrdinals.csv"
        if massey_path.exists():
            print("   Loading Massey ordinals...")
            massey_df = load_massey_ordinals(str(massey_path))
            massey_features = get_all_massey_features(massey_df)
            team_stats = team_stats.merge(
                massey_features, on=["Season", "TeamID"], how="left"
            )
            print(f"   Added {len(massey_features.columns) - 2} Massey features")
        else:
            print("   ⚠️  Massey ordinals not found, skipping")

    # Build matchup features from historical tournament games
    print("   Building matchup features...")
    matchup_df = build_matchup_features(
        team_stats=team_stats,
        tourney_results=data.get("tourney_results"),
        seeds=data.get("seeds"),
    )
    print(f"   Matchup features: {len(matchup_df):,} games × {len(matchup_df.columns)} cols")

    feature_cols = get_feature_columns(matchup_df)
    print(f"   Feature columns ({len(feature_cols)}): {feature_cols[:10]}...")

    # Save processed data
    data.save_processed("matchup_features", matchup_df)
    data.save_processed("team_season_stats", team_stats)

    # ── Stage 3: Model Training & Validation ────────────────────
    print("\n🤖 Stage 3: Model training with Leave-One-March-Out CV...")

    print("\n  ── Logistic Regression (baseline) ──")
    lr_results = leave_one_march_out_cv(
        matchup_df, feature_cols, model_builder=build_logistic_model
    )

    print("\n  ── XGBoost ──")
    xgb_results = leave_one_march_out_cv(
        matchup_df, feature_cols, model_builder=build_xgboost_model
    )

    print("\n  ── LightGBM ──")
    lgbm_results = leave_one_march_out_cv(
        matchup_df, feature_cols, model_builder=build_lightgbm_model
    )

    # ── Stage 4: Ensemble ───────────────────────────────────────
    print("\n🎯 Stage 4: Building ensemble...")

    # Train final models on all historical data
    X_all = np.nan_to_num(matchup_df[feature_cols].values, nan=0.0)
    y_all = matchup_df["Result"].values

    lr_model = build_logistic_model()
    lr_model.fit(X_all, y_all)

    xgb_model = build_xgboost_model()
    xgb_model.fit(X_all, y_all)

    lgbm_model = build_lightgbm_model()
    lgbm_model.fit(X_all, y_all)

    # Get in-sample predictions for weight optimization
    preds = {
        "logistic": lr_model.predict_proba(X_all)[:, 1],
        "xgboost": xgb_model.predict_proba(X_all)[:, 1],
        "lightgbm": lgbm_model.predict_proba(X_all)[:, 1],
    }

    # Use CV Brier scores as weight proxies (lower = more weight)
    brier_scores = {
        "logistic": lr_results["mean_brier"],
        "xgboost": xgb_results["mean_brier"],
        "lightgbm": lgbm_results["mean_brier"],
    }

    # Inverse Brier score weighting
    inv_brier = {k: 1.0 / v for k, v in brier_scores.items()}
    total = sum(inv_brier.values())
    weights = {k: v / total for k, v in inv_brier.items()}

    print(f"\n   Ensemble weights (inverse Brier):")
    for name, w in weights.items():
        print(f"     {name}: {w:.3f} (Brier: {brier_scores[name]:.4f})")

    # ── Stage 5: Generate 2026 Predictions ──────────────────────
    print("\n🔮 Stage 5: Generating 2026 matchup probabilities...")

    # Get 2026 team stats (most recent season)
    current_season = team_stats["Season"].max()
    current_stats = team_stats[team_stats["Season"] == current_season]
    current_seeds = data.get("seeds")
    current_seeds = current_seeds[current_seeds["Season"] == current_season]

    print(f"   Current season: {current_season}")
    print(f"   Tournament teams: {len(current_seeds)}")

    # If no seeds for current season, fall back to most recent tournament
    if len(current_seeds) == 0:
        all_seeds = data.get("seeds")
        fallback_season = all_seeds["Season"].max()
        print(f"   ⚠️  No {current_season} seeds yet — using {fallback_season} for demo")
        current_season = fallback_season
        current_stats = team_stats[team_stats["Season"] == current_season]
        current_seeds = all_seeds[all_seeds["Season"] == current_season]
        print(f"   Tournament teams: {len(current_seeds)}")

    # Generate all possible matchups for tournament teams
    tourney_teams = current_seeds["TeamID"].unique()
    matchups_2026 = []

    for i, team_a in enumerate(sorted(tourney_teams)):
        for team_b in sorted(tourney_teams):
            if team_a < team_b:
                matchups_2026.append({"TeamA": team_a, "TeamB": team_b})

    pred_df = pd.DataFrame(matchups_2026)
    print(f"   Possible matchups: {len(pred_df):,}")

    # Merge features for prediction
    stats_a = current_stats.add_prefix("A_").rename(
        columns={"A_Season": "Season", "A_TeamID": "TeamA"}
    )
    stats_b = current_stats.add_prefix("B_").rename(
        columns={"B_Season": "Season", "B_TeamID": "TeamB"}
    )

    pred_df["Season"] = current_season
    pred_df = pred_df.merge(stats_a, on=["Season", "TeamA"], how="left")
    pred_df = pred_df.merge(stats_b, on=["Season", "TeamB"], how="left")

    # Merge seeds
    from features import parse_seed
    seed_lookup = current_seeds.copy()
    seed_lookup["SeedNum"] = seed_lookup["Seed"].apply(parse_seed)

    seed_a = seed_lookup[["TeamID", "SeedNum"]].rename(
        columns={"TeamID": "TeamA", "SeedNum": "A_Seed"}
    )
    seed_b = seed_lookup[["TeamID", "SeedNum"]].rename(
        columns={"TeamID": "TeamB", "SeedNum": "B_Seed"}
    )
    pred_df = pred_df.merge(seed_a, on="TeamA", how="left")
    pred_df = pred_df.merge(seed_b, on="TeamB", how="left")

    # Compute differentials
    from features import compute_differentials
    pred_df = compute_differentials(pred_df)

    # Ensure all feature columns exist
    for col in feature_cols:
        if col not in pred_df.columns:
            pred_df[col] = 0.0

    X_pred = np.nan_to_num(pred_df[feature_cols].values, nan=0.0)

    # Ensemble prediction
    lr_probs = lr_model.predict_proba(X_pred)[:, 1]
    xgb_probs = xgb_model.predict_proba(X_pred)[:, 1]
    lgbm_probs = lgbm_model.predict_proba(X_pred)[:, 1]

    ensemble_probs = (
        weights["logistic"] * lr_probs
        + weights["xgboost"] * xgb_probs
        + weights["lightgbm"] * lgbm_probs
    )

    pred_df["Prob"] = ensemble_probs
    pred_df["LR_Prob"] = lr_probs
    pred_df["XGB_Prob"] = xgb_probs
    pred_df["LGBM_Prob"] = lgbm_probs

    # Save predictions
    data.save_processed("predictions_2026", pred_df[["TeamA", "TeamB", "Prob"]])

    # ── Stage 5b: Explainability ────────────────────────────────
    explanations = None
    if use_explainability and HAS_EXPLAINABILITY:
        print("\n🔍 Stage 5b: Computing explainability features...")

        # Build the explainability engine
        explainer = ExplainabilityEngine(
            models={"lr": lr_model, "xgb": xgb_model, "lgbm": lgbm_model},
            weights={
                "lr": weights["logistic"],
                "xgb": weights["xgboost"],
                "lgbm": weights["lightgbm"],
            },
            feature_cols=feature_cols,
            historical_matchups=matchup_df,
            teams_df=data.get("teams"),
        )

        # Generate explanations for all 2026 matchups
        explanations = explainer.explain_all(pred_df, progress=True)

        # Save outputs
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)

        explanations_to_csv(explanations, output_dir / "predictions_explained.csv")
        explanations_to_json(explanations, output_dir / "explainability.json")

        print(f"   Saved: predictions_explained.csv ({len(explanations)} matchups)")
        print(f"   Saved: explainability.json")

        # Show a sample explanation
        if explanations:
            # Find an interesting matchup (5v12 or similar upset potential)
            sample_exp = None
            for exp in explanations:
                if exp.team_a_seed <= 5 and exp.team_b_seed >= 10:
                    sample_exp = exp
                    break
            if sample_exp is None:
                sample_exp = explanations[0]

            print("\n   Sample Explanation:")
            print("-" * 60)
            print(print_explanation(sample_exp))

    elif use_explainability and not HAS_EXPLAINABILITY:
        print("\n⚠️  Explainability requested but module not available")
        print("   Run: pip install shap")

    # ── Stage 6: Monte Carlo Bracket Simulation ─────────────────
    print(f"\n🎲 Stage 6: Running {n_simulations:,} Monte Carlo bracket simulations...")

    from bracket_simulator import BracketSimulator

    sim = BracketSimulator(
        prob_matrix=pred_df[["TeamA", "TeamB", "Prob"]],
        seeds=data.get("seeds"),
        teams=data.get("teams"),
        season=current_season,
    )

    sim_results = sim.run_simulations(n_sims=n_simulations)
    sim.print_results(sim_results)

    # ── Stage 7: Pool Strategy ──────────────────────────────────
    pool_recommendations = None
    if show_pool_strategy and HAS_POOL_STRATEGY:
        print(f"\n🎯 Stage 7: Pool strategy for {pool_size}-person pool...")

        public_picks_path = Path(external_dir) / "Public Picks.csv"
        if public_picks_path.exists():
            public_picks = load_public_picks(str(public_picks_path))
            pool_recommendations = recommend_upsets(
                model_probs=pred_df[["TeamA", "TeamB", "Prob"]],
                public_picks=public_picks,
                seeds=data.get("seeds"),
                teams=data.get("teams"),
                season=current_season,
                pool_size=pool_size,
            )
            print_recommendations(pool_recommendations)
        else:
            print("   ⚠️  Public Picks.csv not found, skipping pool strategy")

    # ── Stage 8: Output ─────────────────────────────────────────
    print("\n📋 Stage 8: Generating final bracket...")

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # Championship probabilities to CSV
    champ_df = pd.DataFrame([
        {
            "TeamID": team_id,
            "TeamName": sim.get_team_name(team_id),
            "ChampionshipProb": prob,
            "FinalFourProb": sim_results["final_four_probs"].get(team_id, 0),
        }
        for team_id, prob in sim_results["championship_probs"].items()
    ])
    champ_df.to_csv(output_dir / "championship_probs.csv", index=False)

    # Save pool recommendations if available
    if pool_recommendations and len(pool_recommendations.get('selected', [])) > 0:
        pool_recommendations['selected'].to_csv(
            output_dir / "upset_recommendations.csv", index=False
        )

    print(f"\n✅ Pipeline complete!")
    print(f"   Output: {output_dir}/")
    print(f"   Championship probs: championship_probs.csv")
    print(f"   Predictions: data/processed/predictions_2026.csv")
    if pool_recommendations:
        print(f"   Upset picks: upset_recommendations.csv")
    if explanations:
        print(f"   Explainability: predictions_explained.csv, explainability.json")

    return {
        "sim_results": sim_results,
        "predictions": pred_df,
        "models": {"lr": lr_model, "xgb": xgb_model, "lgbm": lgbm_model},
        "weights": weights,
        "pool_recommendations": pool_recommendations,
        "explanations": explanations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="March Madness 2026 Bracket Predictor")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning")
    parser.add_argument("--tune-trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--no-massey", action="store_true", help="Skip Massey ordinal features")
    parser.add_argument("--pool-size", type=int, default=60, help="Workplace pool size")
    parser.add_argument("--no-pool-strategy", action="store_true", help="Skip pool recommendations")
    parser.add_argument("--sims", type=int, default=10000, help="Number of Monte Carlo simulations")
    parser.add_argument("--explain", action="store_true", help="Generate explainability outputs")
    parser.add_argument("--no-explain", action="store_true", help="Skip explainability (faster)")

    args = parser.parse_args()

    # Default: enable explainability if --explain passed, or if not explicitly disabled
    use_explain = args.explain or (not args.no_explain)

    run_pipeline(
        use_massey=not args.no_massey,
        use_tuning=args.tune,
        tuning_trials=args.tune_trials,
        pool_size=args.pool_size,
        show_pool_strategy=not args.no_pool_strategy,
        n_simulations=args.sims,
        use_explainability=use_explain,
    )
