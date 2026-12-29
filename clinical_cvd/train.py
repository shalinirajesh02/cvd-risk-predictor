"""End-to-end training & evaluation entrypoint for the Indian Clinical CVD AI model."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import torch
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from .config import DATASET_FILENAME, TrainingConfig
from .data_loader import (
    download_indian_cvd_dataset,
    get_feature_columns,
    load_and_validate_dataset,
    prepare_splits,
)
from .features import build_preprocessor
from .multimodal import predict_multimodal_probs, train_tabular_multimodal_branch
from .tabular_models import (
    benchmark_tabular_models,
    compute_clinical_metrics,
    find_screening_threshold,
)


def run_training_pipeline(
    data_path: str | Path | None = None,
    output_dir: str | Path = "artifacts",
    cfg: TrainingConfig | None = None,
) -> Dict[str, Any]:
    """Download/load Indian CVD data, train tabular + PyTorch multimodal branch, and save artifacts."""
    config = cfg or TrainingConfig()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if data_path is None:
        csv_path = download_indian_cvd_dataset(dest_dir=out_path / "data", filename=DATASET_FILENAME)
    else:
        csv_path = Path(data_path)

    df, audit_report = load_and_validate_dataset(csv_path)
    full_report: Dict[str, Any] = {
        "dataset_audit": audit_report,
        "modes": {},
    }

    for mode in config.feature_sets:
        mode_dir = out_path / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        feature_cols = get_feature_columns(mode)
        X_train, X_test, y_train, y_test = prepare_splits(
            df,
            feature_set=mode,
            test_size=config.test_size,
            random_state=config.random_state,
        )

        # 1. Benchmark scikit-learn / GBDT clinical models
        results_df, fitted_pipes, best_name, summary = benchmark_tabular_models(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_columns=feature_cols,
            cv_folds=config.cv_folds,
            random_state=config.random_state,
            screening_recall_target=config.screening_recall_target,
        )
        results_df.to_csv(mode_dir / "benchmark_results.csv", index=False)
        joblib.dump(fitted_pipes[best_name], mode_dir / "best_tabular_pipeline.joblib")

        # 2. Train PyTorch Multimodal Network (Tabular Branch on strictly Indian data)
        preprocessor, _ = build_preprocessor(feature_cols)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.15,
            random_state=config.random_state,
            stratify=y_train,
        )
        prep_fitted = clone(preprocessor)
        X_tr_proc = prep_fitted.fit_transform(X_tr, y_tr)
        X_val_proc = prep_fitted.transform(X_val)
        X_test_proc = prep_fitted.transform(X_test)

        mm_model, mm_history = train_tabular_multimodal_branch(
            X_train_proc=X_tr_proc,
            y_train=y_tr.to_numpy(),
            X_val_proc=X_val_proc,
            y_val=y_val.to_numpy(),
            epochs=config.epochs,
            batch_size=config.batch_size,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            seed=config.random_state,
        )

        val_probs, _ = predict_multimodal_probs(mm_model, X_val_proc)
        mm_screen_thresh = find_screening_threshold(
            y_val.to_numpy(), val_probs, target_recall=config.screening_recall_target
        )
        test_probs, _ = predict_multimodal_probs(mm_model, X_test_proc)
        mm_test_default = compute_clinical_metrics(y_test.to_numpy(), test_probs, threshold=0.50)
        mm_test_screen = compute_clinical_metrics(
            y_test.to_numpy(), test_probs, threshold=mm_screen_thresh
        )

        joblib.dump(prep_fitted, mode_dir / "multimodal_preprocessor.joblib")
        torch.save(
            {
                "state_dict": mm_model.state_dict(),
                "tabular_in_dim": int(X_tr_proc.shape[1]),
                "feature_columns": feature_cols,
                "screening_threshold": float(mm_screen_thresh),
                "imaging_trained": False,
            },
            mode_dir / "clinical_multimodal_net.pt",
        )

        full_report["modes"][mode] = {
            "feature_columns": feature_cols,
            "tabular_benchmark": results_df.to_dict(orient="records"),
            "tabular_summary": summary,
            "multimodal_tabular_branch": {
                "screening_threshold": mm_screen_thresh,
                "test_metrics_default": mm_test_default,
                "test_metrics_screening": mm_test_screen,
                "final_val_loss": mm_history[-1]["val_loss"],
                "imaging_branch_status": (
                    "Initialized (architecture-ready); awaiting Indian DICOM/CT/MRI "
                    "institutional access (e.g., ICADD) for supervised imaging fine-tuning."
                ),
            },
        }

    with open(out_path / "metrics_report.json", "w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2)

    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Clinical Cardiovascular Disease AI on Indian hospital data."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to Cardiovascular_Disease_Dataset.csv (auto-downloads from Mendeley if omitted).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory to write trained models and evaluation reports.",
    )
    args = parser.parse_args()

    report = run_training_pipeline(data_path=args.data_path, output_dir=args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
