"""Tabular clinical ML benchmarking, clinical threshold tuning, and explainability."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .features import build_preprocessor


def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Return a clean suite of interpretable and tree-based clinical models."""
    models: Dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=10,
            random_state=random_state,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=20,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        )
    except ImportError:
        pass

    return models


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute discrimination, calibration, and confusion-matrix clinical metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "precision_ppv": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def find_screening_threshold(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    target_recall: float = 0.90,
) -> float:
    """Select a high-sensitivity screening cutoff (capped at 0.50) meeting target recall."""
    fpr, tpr, thresholds = roc_curve(y_true, oof_probs)
    del fpr  # unused directly; kept for clarity of roc_curve signature
    valid_idxs = np.where(tpr >= target_recall)[0]
    if len(valid_idxs) == 0:
        return 0.50
    # roc_curve thresholds are descending; pick the first threshold reaching target_recall
    chosen = float(thresholds[valid_idxs[0]])
    return float(np.clip(chosen, 0.15, 0.50))


def benchmark_tabular_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: List[str],
    cv_folds: int = 5,
    random_state: int = 42,
    screening_recall_target: float = 0.90,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], str, Dict[str, Any]]:
    """Run stratified CV + held-out test benchmarking across candidate clinical models."""
    preprocessor, _ = build_preprocessor(feature_columns)
    candidates = get_candidate_models(random_state=random_state)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rows: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    thresholds_by_model: Dict[str, float] = {}

    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", estimator),
            ]
        )

        oof_probs = cross_val_predict(
            pipe,
            X_train,
            y_train_arr,
            cv=skf,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        cv_metrics = compute_clinical_metrics(y_train_arr, oof_probs, threshold=0.50)
        screening_thresh = find_screening_threshold(
            y_train_arr, oof_probs, target_recall=screening_recall_target
        )
        thresholds_by_model[name] = screening_thresh

        pipe.fit(X_train, y_train_arr)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_default = compute_clinical_metrics(y_test_arr, test_probs, threshold=0.50)
        test_screen = compute_clinical_metrics(
            y_test_arr, test_probs, threshold=screening_thresh
        )

        fitted_pipelines[name] = pipe
        rows.append(
            {
                "model": name,
                "cv_roc_auc": cv_metrics["roc_auc"],
                "cv_pr_auc": cv_metrics["pr_auc"],
                "cv_f1": cv_metrics["f1_score"],
                "test_roc_auc": test_default["roc_auc"],
                "test_pr_auc": test_default["pr_auc"],
                "test_accuracy": test_default["accuracy"],
                "test_recall": test_default["sensitivity_recall"],
                "test_specificity": test_default["specificity"],
                "test_f1": test_default["f1_score"],
                "test_brier": test_default["brier_score"],
                "screening_threshold": screening_thresh,
                "screening_recall": test_screen["sensitivity_recall"],
                "screening_specificity": test_screen["specificity"],
            }
        )

    results_df = pd.DataFrame(rows).sort_values(
        by=["cv_roc_auc", "test_roc_auc"], ascending=False
    ).reset_index(drop=True)
    best_model_name = str(results_df.iloc[0]["model"])

    # Compute permutation importance on held-out test set for the top model
    best_pipe = fitted_pipelines[best_model_name]
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test_arr,
        n_repeats=15,
        random_state=random_state,
        scoring="roc_auc",
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    best_test_probs = best_pipe.predict_proba(X_test)[:, 1]
    summary = {
        "best_model": best_model_name,
        "best_screening_threshold": thresholds_by_model[best_model_name],
        "best_test_metrics_default": compute_clinical_metrics(
            y_test_arr, best_test_probs, threshold=0.50
        ),
        "best_test_metrics_screening": compute_clinical_metrics(
            y_test_arr, best_test_probs, threshold=thresholds_by_model[best_model_name]
        ),
        "permutation_importance": importance_df.to_dict(orient="records"),
    }
    return results_df, fitted_pipelines, best_model_name, summary
