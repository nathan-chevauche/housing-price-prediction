"""
evaluate.py
-----------
Evaluate the model persisted by ``train.py`` on the held-out test set.

Outputs:
    - Console: RMSE, MAE, R² on the test set.
    - Figures saved under ``models/`` (next to ``best_model.pkl``):
        * predicted_vs_actual.png
        * residuals_distribution.png
        * feature_importance.png   (only if the underlying model exposes one)
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# Make the local `src/` package importable when running this file directly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import DATA_DIR, PROJECT_ROOT  # noqa: E402

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
X_TEST_PATH = os.path.join(DATA_DIR, "X_test.csv")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.csv")

PRED_VS_ACTUAL_PATH = os.path.join(MODELS_DIR, "predicted_vs_actual.png")
RESIDUALS_PATH = os.path.join(MODELS_DIR, "residuals_distribution.png")
FEATURE_IMPORTANCE_PATH = os.path.join(MODELS_DIR, "feature_importance.png")


# -----------------------------------------------------------------------------
# Loading helpers
# -----------------------------------------------------------------------------

def load_artifacts() -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    """
    Load the persisted model and held-out test set.

    Returns
    -------
    (Pipeline, pd.DataFrame, pd.Series)
        ``(model, X_test, y_test)``.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Run `python src/train.py` first."
        )
    if not (os.path.exists(X_TEST_PATH) and os.path.exists(Y_TEST_PATH)):
        raise FileNotFoundError(
            "Test set files not found. Run `python src/train.py` first."
        )

    model: Pipeline = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")
    # ``squeeze`` returns a Series when there is a single column.
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.iloc[:, 0]
    return model, X_test, y_test


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """
    Compute regression metrics: RMSE, MAE, R².

    Returns
    -------
    dict
        Dict with keys ``rmse``, ``mae``, ``r2``.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------

def plot_predicted_vs_actual(
    y_true: pd.Series, y_pred: np.ndarray, output_path: str
) -> None:
    """Scatter plot of predicted vs actual target values."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, edgecolor="none")
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="y = x")
    ax.set_xlabel("Actual MedHouseVal")
    ax.set_ylabel("Predicted MedHouseVal")
    ax.set_title("Predicted vs Actual")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"  saved {os.path.relpath(output_path, PROJECT_ROOT)}")


def plot_residuals(
    y_true: pd.Series, y_pred: np.ndarray, output_path: str
) -> None:
    """Histogram + KDE-like density of residuals (y_true - y_pred)."""
    residuals = y_true.values - y_pred

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=60, alpha=0.75, edgecolor="black")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="zero error")
    ax.set_xlabel("Residual (actual − predicted)")
    ax.set_ylabel("Frequency")
    ax.set_title(
        f"Residuals distribution  (mean={residuals.mean():.3f}, "
        f"std={residuals.std():.3f})"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"  saved {os.path.relpath(output_path, PROJECT_ROOT)}")


def _extract_feature_importance(
    model: Pipeline, feature_names: list[str]
) -> Optional[pd.Series]:
    """
    Return a pandas Series of feature importances (or |coef|) if the
    underlying estimator exposes one, else ``None``.
    """
    estimator = model.named_steps.get("model")
    if estimator is None:
        return None

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_)).ravel()
    else:
        return None

    if len(importances) != len(feature_names):
        # Defensive fallback: generate generic names when shapes disagree.
        feature_names = [f"f{i}" for i in range(len(importances))]

    return pd.Series(importances, index=feature_names).sort_values(ascending=True)


def plot_feature_importance(
    model: Pipeline, feature_names: list[str], output_path: str
) -> bool:
    """
    Plot feature importance if the model exposes one. Returns True if a
    plot was produced.
    """
    importance = _extract_feature_importance(model, feature_names)
    if importance is None:
        print("  [feature_importance] model exposes neither "
              "`feature_importances_` nor `coef_` — skipping.")
        return False

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance.index, importance.values, color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title("Feature importance")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"  saved {os.path.relpath(output_path, PROJECT_ROOT)}")
    return True


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    """Run the full evaluation pipeline."""
    print("=" * 70)
    print("California Housing — model evaluation")
    print("=" * 70)

    print("\n[1/3] Loading model and test set...")
    model, X_test, y_test = load_artifacts()
    print(f"  model: {type(model.named_steps['model']).__name__}")
    print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")

    print("\n[2/3] Computing metrics on the held-out test set...")
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    print(f"  RMSE : {metrics['rmse']:.4f}")
    print(f"  MAE  : {metrics['mae']:.4f}")
    print(f"  R²   : {metrics['r2']:.4f}")

    print("\n[3/3] Generating plots...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    plot_predicted_vs_actual(y_test, y_pred, PRED_VS_ACTUAL_PATH)
    plot_residuals(y_test, y_pred, RESIDUALS_PATH)
    plot_feature_importance(model, list(X_test.columns), FEATURE_IMPORTANCE_PATH)

    print("\nDone.")


if __name__ == "__main__":
    main()
