"""
Validation framework for March Madness prediction.

Key approach: Leave-One-March-Out Cross-Validation (LOMO-CV)
- For each tournament year, train on all OTHER years, predict that year
- Gives honest Brier score estimates across ~17 folds
- Prevents temporal leakage
"""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score
from typing import Any, Callable, Optional


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Brier score (lower is better). This is the Kaggle evaluation metric."""
    return np.mean((y_pred - y_true) ** 2)


def leave_one_march_out_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "Result",
    model_builder: Callable[[], Any] = None,
    min_season: int = 2008,
    max_season: int = 2025,
    verbose: bool = True,
) -> dict:
    """Leave-One-March-Out cross-validation.

    For each tournament year:
    1. Train on all other years' tournament games
    2. Predict the held-out year
    3. Compute Brier score

    Args:
        df: DataFrame with features, target, and 'Season' column
        feature_cols: List of feature column names
        target_col: Name of the target column (0/1)
        model_builder: Callable that returns a fresh model instance
        min_season / max_season: Season range for CV

    Returns:
        Dict with per-fold and aggregate metrics
    """
    if model_builder is None:
        from models import build_logistic_model
        model_builder = build_logistic_model

    seasons = sorted(df[(df["Season"] >= min_season) & (df["Season"] <= max_season)]["Season"].unique())
    # Skip 2020 — no tournament due to COVID
    seasons = [s for s in seasons if s != 2020]

    fold_results = []

    for test_season in seasons:
        train = df[(df["Season"] != test_season) & (df["Season"] >= min_season)]
        test = df[df["Season"] == test_season]

        if len(test) == 0:
            continue

        X_train = train[feature_cols].values
        y_train = train[target_col].values
        X_test = test[feature_cols].values
        y_test = test[target_col].values

        # Handle NaN
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0)

        model = model_builder()
        model.fit(X_train, y_train)

        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred_class = (y_pred_proba > 0.5).astype(int)

        fold_brier = brier_score(y_test, y_pred_proba)
        fold_logloss = log_loss(y_test, y_pred_proba)
        fold_acc = accuracy_score(y_test, y_pred_class)

        fold_results.append({
            "Season": test_season,
            "N_Games": len(test),
            "Brier": fold_brier,
            "LogLoss": fold_logloss,
            "Accuracy": fold_acc,
        })

        if verbose:
            print(
                f"  {test_season}: Brier={fold_brier:.4f}  "
                f"LogLoss={fold_logloss:.4f}  "
                f"Acc={fold_acc:.3f}  "
                f"(n={len(test)})"
            )

    results_df = pd.DataFrame(fold_results)

    summary = {
        "fold_results": results_df,
        "mean_brier": results_df["Brier"].mean(),
        "std_brier": results_df["Brier"].std(),
        "mean_logloss": results_df["LogLoss"].mean(),
        "mean_accuracy": results_df["Accuracy"].mean(),
        "n_folds": len(results_df),
        "total_games": results_df["N_Games"].sum(),
    }

    if verbose:
        print(f"\n  📊 LOMO-CV Summary ({summary['n_folds']} folds, {summary['total_games']} games)")
        print(f"     Mean Brier:    {summary['mean_brier']:.4f} ± {summary['std_brier']:.4f}")
        print(f"     Mean LogLoss:  {summary['mean_logloss']:.4f}")
        print(f"     Mean Accuracy: {summary['mean_accuracy']:.3f}")

    return summary


def evaluate_ensemble(
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """Evaluate an ensemble of model predictions.

    Args:
        predictions: Dict mapping model name to predicted probabilities
        y_true: True binary outcomes
        weights: Optional dict mapping model name to blend weight (must sum to 1)

    Returns:
        Dict with individual and ensemble metrics
    """
    if weights is None:
        n = len(predictions)
        weights = {name: 1.0 / n for name in predictions}

    # Normalize weights
    total_w = sum(weights.values())
    weights = {k: v / total_w for k, v in weights.items()}

    results = {}

    # Individual model scores
    for name, preds in predictions.items():
        results[name] = {
            "brier": brier_score(y_true, preds),
            "accuracy": accuracy_score(y_true, (preds > 0.5).astype(int)),
            "weight": weights.get(name, 0),
        }

    # Ensemble prediction
    ensemble_pred = np.zeros_like(y_true, dtype=float)
    for name, preds in predictions.items():
        ensemble_pred += weights[name] * preds

    results["ensemble"] = {
        "brier": brier_score(y_true, ensemble_pred),
        "accuracy": accuracy_score(y_true, (ensemble_pred > 0.5).astype(int)),
        "weight": 1.0,
    }

    return results


def find_optimal_weights(
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    n_iter: int = 10000,
) -> dict[str, float]:
    """Find optimal ensemble weights via random search.

    Samples random weight combinations and keeps the one with lowest Brier score.
    """
    model_names = list(predictions.keys())
    n_models = len(model_names)
    pred_matrix = np.stack([predictions[name] for name in model_names], axis=0)

    best_brier = float("inf")
    best_weights = np.ones(n_models) / n_models

    for _ in range(n_iter):
        # Sample random weights from Dirichlet distribution
        w = np.random.dirichlet(np.ones(n_models))
        ensemble = (w[:, None] * pred_matrix).sum(axis=0)
        b = brier_score(y_true, ensemble)

        if b < best_brier:
            best_brier = b
            best_weights = w

    return {
        name: float(w) for name, w in zip(model_names, best_weights)
    }
