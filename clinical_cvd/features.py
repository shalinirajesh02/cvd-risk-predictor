"""Clinical feature engineering and leakage-safe preprocessing pipelines."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add clinically meaningful derived vitals/lab interactions without target leakage."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Handle zero cholesterol values as NaN so median imputer restores physiological values
        if "serumcholestrol" in df.columns:
            df.loc[df["serumcholestrol"] <= 0, "serumcholestrol"] = np.nan

        if {"age", "maxheartrate"}.issubset(df.columns):
            predicted_max_hr = np.maximum(220.0 - df["age"].astype(float), 60.0)
            df["hr_reserve_ratio"] = df["maxheartrate"].astype(float) / predicted_max_hr

        if {"restingBP", "age"}.issubset(df.columns):
            df["bp_age_index"] = (df["restingBP"].astype(float) * df["age"].astype(float)) / 100.0

        if {"serumcholestrol", "fastingbloodsugar"}.issubset(df.columns):
            chol = df["serumcholestrol"].astype(float)
            fbs = df["fastingbloodsugar"].astype(float)
            df["metabolic_risk_flag"] = ((chol >= 240.0) & (fbs >= 1.0)).astype(float)

        return df


def build_preprocessor(feature_columns: List[str]) -> Tuple[Pipeline, List[str]]:
    """Build a leakage-safe sklearn preprocessing pipeline for Indian clinical/lab features."""
    numeric_cols = [c for c in NUMERIC_FEATURES if c in feature_columns]
    # Derived columns added by ClinicalFeatureEngineer
    derived_numeric = [
        c
        for c in ["hr_reserve_ratio", "bp_age_index", "metabolic_risk_flag"]
        if (
            (c == "hr_reserve_ratio" and {"age", "maxheartrate"}.issubset(feature_columns))
            or (c == "bp_age_index" and {"restingBP", "age"}.issubset(feature_columns))
            or (c == "metabolic_risk_flag" and {"serumcholestrol", "fastingbloodsugar"}.issubset(feature_columns))
        )
    ]
    all_numeric = numeric_cols + derived_numeric

    if "noofmajorvessels" in feature_columns:
        all_numeric = all_numeric + ["noofmajorvessels"]

    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_columns]
    bin_cols = [c for c in BINARY_FEATURES if c in feature_columns]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, all_numeric),
            ("cat", categorical_pipe, cat_cols),
            ("bin", binary_pipe, bin_cols),
        ],
        remainder="drop",
    )

    full_pipeline = Pipeline(
        steps=[
            ("engineer", ClinicalFeatureEngineer()),
            ("preprocess", col_transformer),
        ]
    )
    return full_pipeline, all_numeric + cat_cols + bin_cols
