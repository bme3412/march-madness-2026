"""
Hyperparameter tuning with Optuna.

Uses Leave-One-March-Out CV to find optimal XGBoost and LightGBM parameters.
Objective: Minimize mean Brier score across held-out tournament years.
"""

import numpy as np
import pandas as pd
from typing import Callable, Optional
import warnings

warnings.filterwarnings("ignore")

try:
    import optuna
    from optuna.samplers import TPESampler
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Brier score (lower is better)."""
    return np.mean((y_pred - y_true) ** 2)


def quick_lomo_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_builder: Callable,
    target_col: str = "Result",
    min_season: int = 2015,  # Fewer folds for faster tuning
    max_season: int = 2025,
) -> float:
    """Quick Leave-One-March-Out CV for hyperparameter tuning.

    Uses fewer folds (2015-2025) than full validation for speed.
    Returns mean Brier score.
    """
    seasons = sorted(df[(df["Season"] >= min_season) & (df["Season"] <= max_season)]["Season"].unique())
    seasons = [s for s in seasons if s != 2020]  # Skip COVID year

    brier_scores = []

    for test_season in seasons:
        train = df[(df["Season"] != test_season) & (df["Season"] >= 2008)]
        test = df[df["Season"] == test_season]

        if len(test) == 0:
            continue

        X_train = np.nan_to_num(train[feature_cols].values, nan=0.0)
        y_train = train[target_col].values
        X_test = np.nan_to_num(test[feature_cols].values, nan=0.0)
        y_test = test[target_col].values

        model = model_builder()
        model.fit(X_train, y_train)

        y_pred = model.predict_proba(X_test)[:, 1]
        brier_scores.append(brier_score(y_test, y_pred))

    return np.mean(brier_scores)


def create_xgboost_objective(df: pd.DataFrame, feature_cols: list[str]):
    """Create Optuna objective for XGBoost tuning."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": 42,
            "verbosity": 0,
        }

        def model_builder():
            return xgb.XGBClassifier(**params)

        return quick_lomo_cv(df, feature_cols, model_builder)

    return objective


def create_lightgbm_objective(df: pd.DataFrame, feature_cols: list[str]):
    """Create Optuna objective for LightGBM tuning."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "objective": "binary",
            "metric": "binary_logloss",
            "random_state": 42,
            "verbose": -1,
        }

        def model_builder():
            return lgb.LGBMClassifier(**params)

        return quick_lomo_cv(df, feature_cols, model_builder)

    return objective


def tune_xgboost(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_trials: int = 100,
    timeout: Optional[int] = None,
) -> dict:
    """Tune XGBoost hyperparameters with Optuna.

    Args:
        df: Training DataFrame with features and 'Result' column
        feature_cols: List of feature column names
        n_trials: Number of optimization trials
        timeout: Optional timeout in seconds

    Returns:
        Dict with best parameters and Brier score
    """
    if not HAS_OPTUNA:
        raise ImportError("optuna not installed. pip install optuna")
    if xgb is None:
        raise ImportError("xgboost not installed. pip install xgboost")

    print(f"  Tuning XGBoost ({n_trials} trials)...")

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    objective = create_xgboost_objective(df, feature_cols)

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    print(f"  Best Brier: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    return {
        "best_params": study.best_params,
        "best_brier": study.best_value,
        "study": study,
    }


def tune_lightgbm(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_trials: int = 100,
    timeout: Optional[int] = None,
) -> dict:
    """Tune LightGBM hyperparameters with Optuna."""
    if not HAS_OPTUNA:
        raise ImportError("optuna not installed. pip install optuna")
    if lgb is None:
        raise ImportError("lightgbm not installed. pip install lightgbm")

    print(f"  Tuning LightGBM ({n_trials} trials)...")

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    objective = create_lightgbm_objective(df, feature_cols)

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    print(f"  Best Brier: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    return {
        "best_params": study.best_params,
        "best_brier": study.best_value,
        "study": study,
    }


def tune_all_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_trials: int = 50,
) -> dict:
    """Tune both XGBoost and LightGBM, return best params for each.

    Args:
        df: Training DataFrame
        feature_cols: Feature column names
        n_trials: Trials per model

    Returns:
        Dict with tuned parameters for each model
    """
    results = {}

    print("\n🔧 Hyperparameter Tuning with Optuna")
    print("=" * 50)

    # XGBoost
    xgb_result = tune_xgboost(df, feature_cols, n_trials=n_trials)
    results["xgboost"] = xgb_result

    # LightGBM
    lgbm_result = tune_lightgbm(df, feature_cols, n_trials=n_trials)
    results["lightgbm"] = lgbm_result

    # Summary
    print("\n📊 Tuning Results")
    print("-" * 50)
    print(f"XGBoost:  Brier = {xgb_result['best_brier']:.4f}")
    print(f"LightGBM: Brier = {lgbm_result['best_brier']:.4f}")

    return results


def save_tuned_params(results: dict, filepath: str = "output/tuned_params.json"):
    """Save tuned parameters to JSON for later use."""
    import json
    from pathlib import Path

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    params = {
        "xgboost": {
            "best_params": results["xgboost"]["best_params"],
            "best_brier": results["xgboost"]["best_brier"],
        },
        "lightgbm": {
            "best_params": results["lightgbm"]["best_params"],
            "best_brier": results["lightgbm"]["best_brier"],
        },
    }

    with open(filepath, "w") as f:
        json.dump(params, f, indent=2)

    print(f"  💾 Saved tuned params to {filepath}")


def load_tuned_params(filepath: str = "output/tuned_params.json") -> dict:
    """Load previously tuned parameters."""
    import json

    with open(filepath, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    # Example usage
    print("Optuna tuning module loaded.")
    print(f"Optuna available: {HAS_OPTUNA}")
    print(f"XGBoost available: {xgb is not None}")
    print(f"LightGBM available: {lgb is not None}")
