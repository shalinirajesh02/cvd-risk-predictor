"""Hospital blood/lab report text and structured dictionary parser."""

import re
from typing import Any, Dict, List, Tuple

import pandas as pd

from .config import PHYSIOLOGICAL_BOUNDS


def parse_hospital_lab_text(report_text: str) -> Tuple[Dict[str, Any], List[str]]:
    """Extract standard Indian hospital blood & clinical report fields from raw text.

    Supports flexible phrasing common in Indian pathology/cardiology reports
    (e.g., 'Fasting Blood Sugar: 138 mg/dL', 'Total Cholesterol: 245 mg/dl',
    'BP: 146/92 mmHg', 'Age: 58 yrs', 'Sex: Male').
    """
    text = report_text or ""
    extracted: Dict[str, Any] = {}
    warnings: List[str] = []

    age_match = re.search(r"\bage\s*[:=\-]?\s*(\d{1,3})\b", text, flags=re.IGNORECASE)
    if age_match:
        extracted["age"] = int(age_match.group(1))

    sex_match = re.search(r"\b(?:sex|gender)\s*[:=\-]?\s*(male|female|m|f)\b", text, flags=re.IGNORECASE)
    if sex_match:
        val = sex_match.group(1).lower()
        extracted["gender"] = 1 if val in ("male", "m") else 0

    bp_match = re.search(
        r"\b(?:resting\s*bp|blood\s*pressure|bp)\s*[:=\-]?\s*(\d{2,3})(?:\s*/\s*\d{2,3})?",
        text,
        flags=re.IGNORECASE,
    )
    if bp_match:
        extracted["restingBP"] = int(bp_match.group(1))

    chol_match = re.search(
        r"\b(?:serum\s*cholest[eo]rol|total\s*cholesterol|cholesterol)\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if chol_match:
        extracted["serumcholestrol"] = float(chol_match.group(1))

    fbs_match = re.search(
        r"\b(?:fasting\s*blood\s*sugar|fasting\s*glucose|fbs)\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if fbs_match:
        fbs_mg_dl = float(fbs_match.group(1))
        extracted["fastingbloodsugar"] = 1 if fbs_mg_dl > 120.0 else 0
        extracted["_raw_fbs_mg_dl"] = fbs_mg_dl

    hr_match = re.search(
        r"\b(?:max(?:imum)?\s*heart\s*rate|heart\s*rate|hr|pulse)\s*[:=\-]?\s*(\d{2,3})",
        text,
        flags=re.IGNORECASE,
    )
    if hr_match:
        extracted["maxheartrate"] = int(hr_match.group(1))

    oldpeak_match = re.search(
        r"\b(?:oldpeak|st\s*depression)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if oldpeak_match:
        extracted["oldpeak"] = float(oldpeak_match.group(1))

    vessels_match = re.search(
        r"\b(?:major\s*vessels|vessels\s*colored)\s*[:=\-]?\s*([0-3])\b",
        text,
        flags=re.IGNORECASE,
    )
    if vessels_match:
        extracted["noofmajorvessels"] = int(vessels_match.group(1))

    if re.search(r"\bexercise[\s\-]*induced\s*angina\s*[:=\-]?\s*(yes|positive|1)\b", text, flags=re.IGNORECASE):
        extracted["exerciseangina"] = 1
    elif re.search(r"\bexercise[\s\-]*induced\s*angina\s*[:=\-]?\s*(no|negative|0)\b", text, flags=re.IGNORECASE):
        extracted["exerciseangina"] = 0

    for field, (low, high) in PHYSIOLOGICAL_BOUNDS.items():
        if field in extracted:
            val = float(extracted[field])
            if val < low or val > high:
                warnings.append(
                    f"Value {val} for '{field}' is outside expected physiological bounds ({low}-{high})."
                )

    return extracted, warnings


def normalize_patient_record(
    record: Dict[str, Any],
    feature_columns: List[str],
    defaults: Dict[str, Any] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Convert a structured hospital lab/clinical dict into a validated 1-row DataFrame."""
    base_defaults: Dict[str, Any] = {
        "age": 52,
        "gender": 1,
        "restingBP": 130,
        "serumcholestrol": 210,
        "fastingbloodsugar": 0,
        "chestpain": 0,
        "restingelectro": 0,
        "maxheartrate": 145,
        "exerciseangina": 0,
        "oldpeak": 0.5,
        "slope": 1,
        "noofmajorvessels": 0,
    }
    if defaults:
        base_defaults.update(defaults)

    row: Dict[str, Any] = {}
    imputed_fields: List[str] = []

    # Support passing raw fasting_glucose_mg_dl alongside dataset binary fastingbloodsugar
    working = dict(record)
    if "fasting_glucose_mg_dl" in working and "fastingbloodsugar" not in working:
        working["fastingbloodsugar"] = 1 if float(working["fasting_glucose_mg_dl"]) > 120.0 else 0

    for col in feature_columns:
        if col in working and working[col] is not None:
            row[col] = working[col]
        else:
            row[col] = base_defaults[col]
            imputed_fields.append(col)

    return pd.DataFrame([row], columns=feature_columns), imputed_fields
