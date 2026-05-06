"""
preprocessing.py
----------------
Data loading and preprocessing utilities for the California Housing
price-prediction project.

Exposes:
    - load_data():            fetch the raw California Housing dataset.
    - get_features_and_target(): split a DataFrame into X (features) and y (target).
    - build_preprocessor():   build a ColumnTransformer with imputation + scaling.
"""

from __future__ import annotations

import os
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

RANDOM_STATE = 42
TARGET_COLUMN = "MedHouseVal"

# Project root is the parent of the `src/` directory containing this file.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """
    Load the California Housing dataset from scikit-learn into a pandas DataFrame.

    The returned DataFrame contains the original 8 numerical features
    (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude,
    Longitude) plus the target column ``MedHouseVal`` (median house value
    expressed in 100,000 USD).

    Returns
    -------
    pd.DataFrame
        DataFrame with shape (20640, 9).
    """
    dataset = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = dataset.frame.copy()

    # Make sure the target column has a stable name.
    if "MedHouseVal" not in df.columns and dataset.target.name in df.columns:
        df = df.rename(columns={dataset.target.name: TARGET_COLUMN})

    return df


def get_features_and_target(
    df: pd.DataFrame, target: str = TARGET_COLUMN
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split a DataFrame into a feature matrix ``X`` and a target vector ``y``.

    Parameters
    ----------
    df : pd.DataFrame
        Full DataFrame including the target column.
    target : str, default=TARGET_COLUMN
        Name of the target column.

    Returns
    -------
    (pd.DataFrame, pd.Series)
        Tuple ``(X, y)`` where ``X`` contains all columns except the target
        and ``y`` is the target column.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in DataFrame.")

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()
    return X, y


def build_preprocessor(numerical_features: list[str] | None = None) -> ColumnTransformer:
    """
    Build a ColumnTransformer that imputes missing values with the median
    and standardises numerical features.

    All California Housing features are numerical, so a single numerical
    pipeline is sufficient. The function still accepts the list explicitly so
    the same code path works on subsets or extended versions of the dataset.

    Parameters
    ----------
    numerical_features : list[str] or None
        Names of the numerical columns to transform. If ``None``, the eight
        original California Housing features are used.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessor ready to be plugged into a sklearn Pipeline.
    """
    if numerical_features is None:
        numerical_features = [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude",
        ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
        ],
        remainder="drop",
    )

    return preprocessor


# -----------------------------------------------------------------------------
# Standalone entry point — quick smoke test of the module
# -----------------------------------------------------------------------------

def _main() -> None:
    """Smoke-test the preprocessing utilities when run as a script."""
    print("[preprocessing] Loading California Housing dataset...")
    df = load_data()
    print(f"  shape           : {df.shape}")
    print(f"  columns         : {list(df.columns)}")
    print(f"  missing values  : {int(df.isna().sum().sum())}")

    X, y = get_features_and_target(df)
    print(f"  X shape         : {X.shape}")
    print(f"  y shape         : {y.shape}")
    print(f"  y stats         : mean={y.mean():.3f}, std={y.std():.3f}")

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    print(f"  X_transformed   : {X_transformed.shape}")
    print("[preprocessing] OK.")


if __name__ == "__main__":
    _main()
