"""Interactive Gradio Clinical Decision Support Demo for Hospital Reports + Cardiac Imaging."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import torch

from .config import CHEST_PAIN_LABELS, RESTING_ECG_LABELS, SLOPE_LABELS
from .multimodal import (
    ClinicalMultimodalNet,
    predict_multimodal_probs,
    prepare_imaging_tensor,
)
from .report_parser import normalize_patient_record, parse_hospital_lab_text


def load_inference_bundle(mode_dir: str | Path) -> Dict[str, Any]:
    """Load saved tabular pipeline, PyTorch multimodal network, and preprocessor."""
    base = Path(mode_dir)
    tabular_pipe = joblib.load(base / "best_tabular_pipeline.joblib")
    mm_prep = joblib.load(base / "multimodal_preprocessor.joblib")
    ckpt = torch.load(base / "clinical_multimodal_net.pt", map_location="cpu")

    mm_net = ClinicalMultimodalNet(tabular_in_dim=ckpt["tabular_in_dim"])
    mm_net.load_state_dict(ckpt["state_dict"])
    mm_net.imaging_trained = bool(ckpt.get("imaging_trained", False))
    mm_net.eval()

    return {
        "tabular_pipe": tabular_pipe,
        "mm_prep": mm_prep,
        "mm_net": mm_net,
        "feature_columns": ckpt["feature_columns"],
        "screening_threshold": float(ckpt.get("screening_threshold", 0.40)),
    }


def predict_patient_risk(
    bundle: Dict[str, Any],
    patient_dict: Dict[str, Any],
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Predict CVD risk from structured hospital lab/clinical inputs and optional imaging."""
    feature_cols = bundle["feature_columns"]
    df_row, imputed = normalize_patient_record(patient_dict, feature_cols)

    tabular_prob = float(bundle["tabular_pipe"].predict_proba(df_row)[0, 1])

    X_proc = bundle["mm_prep"].transform(df_row)
    img_tensor = prepare_imaging_tensor(image_path) if image_path else None
    mm_probs, img_gate = predict_multimodal_probs(
        bundle["mm_net"], X_proc, image_tensor=img_tensor
    )
    mm_prob = float(mm_probs[0])

    # Use strictly-Indian trained tabular probability; report imaging status transparently
    final_prob = 0.60 * tabular_prob + 0.40 * mm_prob
    thresh = bundle["screening_threshold"]

    if final_prob >= max(thresh, 0.70):
        risk_tier = "HIGH RISK"
    elif final_prob >= thresh:
        risk_tier = "MODERATE / SCREEN-POSITIVE"
    else:
        risk_tier = "LOW RISK"

    imaging_note = "No imaging uploaded (Tabular Indian Blood/Lab + Clinical mode)."
    if image_path and not bundle["mm_net"].imaging_trained:
        imaging_note = (
            "Cardiac CT/MRI scan loaded & preprocessed through tensor pipeline, "
            "but imaging fusion gate is masked because no public Indian cardiac CT/MRI "
            "training cohort was used (strict Indian-data provenance enforced)."
        )
    elif image_path and bundle["mm_net"].imaging_trained:
        imaging_note = f"Multimodal fusion active (mean imaging gate weight={img_gate:.3f})."

    return {
        "risk_probability": final_prob,
        "tabular_model_probability": tabular_prob,
        "multimodal_net_probability": mm_prob,
        "screening_threshold": thresh,
        "risk_tier": risk_tier,
        "imputed_defaults": imputed,
        "imaging_status": imaging_note,
    }


def launch_gradio_app(artifacts_root: str | Path = "artifacts", share: bool = True) -> None:
    """Launch an interactive Gradio web interface (ideal for Google Colab demos)."""
    import gradio as gr

    bundles = {
        "full": load_inference_bundle(Path(artifacts_root) / "full"),
        "non_invasive": load_inference_bundle(Path(artifacts_root) / "non_invasive"),
    }

    def _run_ui(
        mode: str,
        raw_report_text: str,
        age: float,
        gender_label: str,
        resting_bp: float,
        serum_chol: float,
        fasting_fbs_mg_dl: float,
        chest_pain_label: str,
        rest_ecg_label: str,
        max_hr: float,
        exercise_angina_label: str,
        oldpeak: float,
        slope_label: str,
        major_vessels: int,
        imaging_file: Optional[str],
    ) -> Tuple[str, Dict[str, Any]]:
        cp_rev = {v: k for k, v in CHEST_PAIN_LABELS.items()}
        ecg_rev = {v: k for k, v in RESTING_ECG_LABELS.items()}
        slope_rev = {v: k for k, v in SLOPE_LABELS.items()}

        record: Dict[str, Any] = {
            "age": int(age),
            "gender": 1 if gender_label == "Male" else 0,
            "restingBP": float(resting_bp),
            "serumcholestrol": float(serum_chol),
            "fastingbloodsugar": 1 if float(fasting_fbs_mg_dl) > 120.0 else 0,
            "chestpain": cp_rev.get(chest_pain_label, 0),
            "restingelectro": ecg_rev.get(rest_ecg_label, 0),
            "maxheartrate": float(max_hr),
            "exerciseangina": 1 if exercise_angina_label == "Yes" else 0,
            "oldpeak": float(oldpeak),
            "slope": slope_rev.get(slope_label, 1),
            "noofmajorvessels": int(major_vessels),
        }

        parse_warnings = []
        if raw_report_text and raw_report_text.strip():
            parsed, parse_warnings = parse_hospital_lab_text(raw_report_text)
            record.update({k: v for k, v in parsed.items() if not k.startswith("_")})

        bundle = bundles["full"] if mode.startswith("Full") else bundles["non_invasive"]
        result = predict_patient_risk(bundle, record, image_path=imaging_file)
        if parse_warnings:
            result["parser_warnings"] = parse_warnings

        summary_md = (
            f"### Prediction: **{result['risk_tier']}** "
            f"({result['risk_probability'] * 100:.1f}% estimated CVD probability)\n\n"
            f"- **Screening Cutoff:** `{result['screening_threshold'] * 100:.1f}%`\n"
            f"- **Imaging Pipeline Status:** {result['imaging_status']}\n"
            f"- **Clinical Disclaimer:** Research & clinical decision-support prototype trained on "
            f"Indian hospital data (DOI `10.17632/dzz48mvjht.1`); not a standalone medical diagnosis."
        )
        return summary_md, result

    demo = gr.Interface(
        fn=_run_ui,
        inputs=[
            gr.Radio(
                ["Full (Lab + Clinical + Fluoroscopy Vessels)", "Non-Invasive Screening (Blood/Lab + Vitals + ECG)"],
                value="Non-Invasive Screening (Blood/Lab + Vitals + ECG)",
                label="Clinical Assessment Mode",
            ),
            gr.Textbox(
                lines=3,
                placeholder="Optional: paste hospital lab text e.g. 'Age: 58, Sex: Male, BP: 150/92 mmHg, Total Cholesterol: 256 mg/dL, Fasting Blood Sugar: 142 mg/dL'",
                label="Optional Hospital Report Text (Auto-Parsed)",
            ),
            gr.Slider(18, 100, value=55, step=1, label="Age (years)"),
            gr.Radio(["Male", "Female"], value="Male", label="Gender"),
            gr.Slider(80, 220, value=138, step=1, label="Resting BP (systolic mmHg)"),
            gr.Slider(100, 560, value=240, step=1, label="Serum Cholesterol (mg/dL)"),
            gr.Slider(60, 350, value=132, step=1, label="Fasting Blood Sugar (mg/dL, >120 flagged high)"),
            gr.Dropdown(list(CHEST_PAIN_LABELS.values()), value="Typical Angina", label="Chest Pain Type"),
            gr.Dropdown(list(RESTING_ECG_LABELS.values()), value="ST-T Wave Abnormality", label="Resting ECG"),
            gr.Slider(60, 220, value=135, step=1, label="Max Heart Rate Achieved (bpm)"),
            gr.Radio(["No", "Yes"], value="No", label="Exercise-Induced Angina"),
            gr.Slider(0.0, 6.2, value=1.4, step=0.1, label="ST Depression (Oldpeak)"),
            gr.Dropdown(list(SLOPE_LABELS.values()), value="Flat", label="Peak Exercise ST Slope"),
            gr.Slider(0, 3, value=0, step=1, label="Major Vessels Colored by Fluoroscopy (Full mode only)"),
            gr.File(label="Optional Cardiac CT / MRI Scan (.png, .jpg, .dcm, .nii)", type="filepath"),
        ],
        outputs=[
            gr.Markdown(label="Clinical Risk Assessment"),
            gr.JSON(label="Structured Clinical Output"),
        ],
        title="Indian Clinical Cardiovascular Disease AI (Blood/Lab + Imaging Architecture)",
        description=(
            "Trained strictly on Indian hospital cardiovascular data (Mendeley DOI: 10.17632/dzz48mvjht.1) "
            "with a modality-gated PyTorch multimodal architecture ready for institutional Indian CT/MRI DICOMs."
        ),
    )
    demo.launch(share=share)
