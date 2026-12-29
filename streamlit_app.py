# streamlit_app.py  (put this at the top level of the repo, next to the clinical_cvd folder)
import tempfile
from pathlib import Path

import streamlit as st

from clinical_cvd.app import load_inference_bundle, predict_patient_risk
from clinical_cvd.config import CHEST_PAIN_LABELS, RESTING_ECG_LABELS, SLOPE_LABELS
from clinical_cvd.report_parser import parse_hospital_lab_text

st.set_page_config(page_title="Indian CVD Risk Predictor", layout="wide")


@st.cache_resource
def get_bundles():
    root = Path("artifacts")
    return {
        "Full (Lab + Clinical + Fluoroscopy Vessels)": load_inference_bundle(root / "full"),
        "Non-Invasive Screening (Blood/Lab + Vitals + ECG)": load_inference_bundle(root / "non_invasive"),
    }


st.title("Indian Clinical Cardiovascular Disease AI")
st.caption(
    "Trained on Indian hospital data (Mendeley DOI 10.17632/dzz48mvjht.1). "
    "Research prototype, not a medical diagnosis."
)

bundles = get_bundles()
mode = st.radio("Clinical assessment mode", list(bundles.keys()), index=1)
report_text = st.text_area(
    "Optional hospital report text (auto-parsed)",
    placeholder="Age: 58, Sex: Male, BP: 150/92 mmHg, Total Cholesterol: 256 mg/dL, Fasting Blood Sugar: 142 mg/dL",
)

c1, c2 = st.columns(2)
with c1:
    age = st.slider("Age (years)", 18, 100, 55)
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    bp = st.slider("Resting BP (systolic mmHg)", 80, 220, 138)
    chol = st.slider("Serum cholesterol (mg/dL)", 100, 560, 240)
    fbs = st.slider("Fasting blood sugar (mg/dL, above 120 is high)", 60, 350, 132)
    cp = st.selectbox("Chest pain type", list(CHEST_PAIN_LABELS.values()))
with c2:
    ecg = st.selectbox("Resting ECG", list(RESTING_ECG_LABELS.values()))
    max_hr = st.slider("Max heart rate achieved (bpm)", 60, 220, 135)
    angina = st.radio("Exercise-induced angina", ["No", "Yes"], horizontal=True)
    oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.2, 1.4, 0.1)
    slope = st.selectbox("Peak exercise ST slope", list(SLOPE_LABELS.values()))
    vessels = st.slider("Major vessels colored by fluoroscopy (Full mode only)", 0, 3, 0)

scan = st.file_uploader("Optional cardiac CT / MRI scan", type=["png", "jpg", "jpeg", "dcm", "nii", "gz"])

if st.button("Predict risk", type="primary"):
    cp_rev = {v: k for k, v in CHEST_PAIN_LABELS.items()}
    ecg_rev = {v: k for k, v in RESTING_ECG_LABELS.items()}
    slope_rev = {v: k for k, v in SLOPE_LABELS.items()}

    record = {
        "age": int(age),
        "gender": 1 if gender == "Male" else 0,
        "restingBP": float(bp),
        "serumcholestrol": float(chol),
        "fastingbloodsugar": 1 if float(fbs) > 120.0 else 0,
        "chestpain": cp_rev.get(cp, 0),
        "restingelectro": ecg_rev.get(ecg, 0),
        "maxheartrate": float(max_hr),
        "exerciseangina": 1 if angina == "Yes" else 0,
        "oldpeak": float(oldpeak),
        "slope": slope_rev.get(slope, 1),
        "noofmajorvessels": int(vessels),
    }

    warnings = []
    if report_text.strip():
        parsed, warnings = parse_hospital_lab_text(report_text)
        record.update({k: v for k, v in parsed.items() if not k.startswith("_")})

    image_path = None
    if scan is not None:
        suffix = "".join(Path(scan.name).suffixes)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(scan.getbuffer())
            image_path = tmp.name

    result = predict_patient_risk(bundles[mode], record, image_path=image_path)
    if warnings:
        result["parser_warnings"] = warnings

    st.subheader(f"Prediction: {result['risk_tier']}")
    st.metric("Estimated CVD probability", f"{result['risk_probability'] * 100:.1f}%")
    st.write(f"Screening cutoff: {result['screening_threshold'] * 100:.1f}%")
    st.write(f"Imaging status: {result['imaging_status']}")
    st.json(result)