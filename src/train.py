"""
train.py
--------
Train, compare and tune regression models for the California Housing dataset.

Pipeline:
    1. Load data and split into train / test sets (random_state=42).
    2. Build full sklearn Pipelines (preprocessor + estimator) for:
         - Linear Regression
         - Ridge
         - Lasso
         - Random Forest
         - Gradient Boosting
    3. Compare them with 5-fold cross-validation on RMSE.
    4. Run GridSearchCV on the best-performing model.
    5. Persist the tuned model to ``models/best_model.pkl`` and the
       held-out test set to ``data/X_test.csv`` / ``data/y_test.csv``.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# Make the local `src/` package importable when running this file directly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import (  # noqa: E402  (import after sys.path tweak)
    DATA_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    build_preprocessor,
    get_features_and_target,
    load_data,
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
X_TEST_PATH = os.path.join(DATA_DIR, "X_test.csv")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.csv")

TEST_SIZE = 0.2
CV_FOLDS = 5


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def build_model_pipelines() -> Dict[str, Pipeline]:
    """
    Build a dictionary of full sklearn Pipelines (preprocessor + estimator).

    Returns
    -------
    dict[str, Pipeline]
        Mapping ``model_name -> Pipeline``.
    """
    estimators = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=RANDOM_STATE),
        "Lasso": Lasso(random_state=RANDOM_STATE, max_iter=10_000),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    pipelines: Dict[str, Pipeline] = {}
    for name, estimator in estimators.items():
        pipelines[name] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
    return pipelines


def cross_validate_models(
    pipelines: Dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """
    Compare pipelines using k-fold cross-validation, scored with RMSE.

    Parameters
    ----------
    pipelines : dict[str, Pipeline]
        Pipelines to compare.
    X, y : pd.DataFrame, pd.Series
        Training data.
    n_splits : int, default=5
        Number of folds.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``model``, ``rmse_mean``, ``rmse_std``,
        sorted by ascending mean RMSE.
    """
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, pipeline in pipelines.items():
        t0 = time.perf_counter()
        # ``neg_root_mean_squared_error`` returns negative RMSE — flip the sign.
        neg_rmse = cross_val_score(
            pipeline,
            X,
            y,
            scoring="neg_root_mean_squared_error",
            cv=kfold,
            n_jobs=-1,
        )
        rmse = -neg_rmse
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "model": name,
                "rmse_mean": rmse.mean(),
                "rmse_std": rmse.std(),
                "fit_time_s": elapsed,
            }
        )
        print(
            f"  {name:<18s} RMSE = {rmse.mean():.4f} (+/- {rmse.std():.4f})"
            f"   [{elapsed:.1f}s]"
        )

    results = pd.DataFrame(rows).sort_values("rmse_mean").reset_index(drop=True)
    return results


def get_param_grid(model_name: str) -> dict:
    """
    Return a small but meaningful GridSearchCV parameter grid for ``model_name``.

    Grids are intentionally compact to keep the run fast on a laptop while
    still exploring the most impactful hyperparameters.
    """
    grids = {
        "LinearRegression": {},  # no hyperparameters worth tuning
        "Ridge": {
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
        "Lasso": {
            "model__alpha": [0.001, 0.01, 0.1, 1.0],
        },
        "RandomForest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        },
        "GradientBoosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
    }
    return grids.get(model_name, {})


def tune_best_model(
    best_name: str,
    best_pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
) -> Tuple[Pipeline, dict, float]:
    """
    Run GridSearchCV on the best pipeline.

    Returns
    -------
    (Pipeline, dict, float)
        ``(best_estimator, best_params, best_rmse)``.
    """
    param_grid = get_param_grid(best_name)
    if not param_grid:
        # Nothing to tune — just refit on the full training set.
        print(f"[tune] '{best_name}' has no grid; refitting as-is.")
        best_pipeline.fit(X, y)
        return best_pipeline, {}, float("nan")

    print(f"[tune] GridSearchCV on '{best_name}' with grid: {param_grid}")
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=best_pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=kfold,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    search.fit(X, y)
    best_rmse = -search.best_score_
    print(f"[tune] best params : {search.best_params_}")
    print(f"[tune] best RMSE   : {best_rmse:.4f}")
    return search.best_estimator_, search.best_params_, best_rmse


def save_artifacts(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Persist the trained model and the held-out test set to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_test.to_csv(Y_TEST_PATH, index=False)

    print(f"[save] model     -> {os.path.relpath(MODEL_PATH, PROJECT_ROOT)}")
    print(f"[save] X_test    -> {os.path.relpath(X_TEST_PATH, PROJECT_ROOT)}")
    print(f"[save] y_test    -> {os.path.relpath(Y_TEST_PATH, PROJECT_ROOT)}")


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def main() -> None:
    """Run the full training pipeline end-to-end."""
    print("=" * 70)
    print("California Housing — model training pipeline")
    print("=" * 70)

    # 1) Load data
    print("\n[1/5] Loading data...")
    df = load_data()
    X, y = get_features_and_target(df)
    print(f"  full dataset: X={X.shape}, y={y.shape}")

    # 2) Train/test split
    print("\n[2/5] Train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"  train: {X_train.shape}, test: {X_test.shape}")

    # 3) Build & cross-validate pipelines
    print(f"\n[3/5] Cross-validating models ({CV_FOLDS}-fold, RMSE)...")
    pipelines = build_model_pipelines()
    cv_results = cross_validate_models(pipelines, X_train, y_train)
    print("\nCV ranking (lower RMSE is better):")
    print(cv_results.to_string(index=False))

    # 4) Tune the winner
    best_name = cv_results.iloc[0]["model"]
    print(f"\n[4/5] Best CV model: '{best_name}' — running GridSearchCV...")
    best_pipeline, best_params, best_rmse = tune_best_model(
        best_name, pipelines[best_name], X_train, y_train
    )

    # 5) Persist artifacts
    print("\n[5/5] Saving artifacts...")
    save_artifacts(best_pipeline, X_test, y_test)

    # Quick sanity check on the held-out test set.
    test_preds = best_pipeline.predict(X_test)
    test_rmse = float(np.sqrt(np.mean((test_preds - y_test.values) ** 2)))
    print(f"\nHold-out test RMSE: {test_rmse:.4f}")
    print("\nDone. Run `python src/evaluate.py` to score the saved model.")


if __name__ == "__main__":
    main()
