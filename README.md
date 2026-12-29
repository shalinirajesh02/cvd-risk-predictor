# Indian Clinical Cardiovascular Disease (CVD) AI

A clinical decision-support and risk-prediction AI pipeline built strictly around **Indian hospital cardiovascular data** (Mendeley Data DOI: `10.17632/dzz48mvjht.1`, CC BY 4.0), featuring:

1. **Two Clinical Evaluation Modes:**
   - **Full Clinical + Lab + Fluoroscopy Mode (`full`)**: Uses all 12 clinical, blood/lab, ECG, and fluoroscopy-derived attributes.
   - **Non-Invasive Screening Mode (`non_invasive`)**: Excludes invasive/fluoroscopy-derived `noofmajorvessels` to model realistic outpatient hospital blood/lab + ECG screening.
2. **Hospital Blood/Lab Report Parser (`clinical_cvd/report_parser.py`):**
   - Extracts Age, Sex, Resting BP, Serum Cholesterol (`mg/dL`), Fasting Blood Sugar (`mg/dL` -> `> 120 mg/dL` indicator), Max Heart Rate, ST Depression (`oldpeak`), Exercise-Induced Angina, and Major Vessels from unstructured hospital lab text or structured JSON dictionaries.
3. **Modality-Gated Multimodal PyTorch Architecture (`clinical_cvd/multimodal.py`):**
   - `ClinicalMultimodalNet` pairs a residual tabular encoder (`TabularClinicalEncoder`) with a cardiac CT/MRI imaging encoder (`LightweightCardiacCNN` / `ResNetCardiacEncoder`) and a `ModalityGatedFusionHead`.
   - When cardiac CT/MRI scans are absent (or when strict Indian-only training data lacks open-access DICOMs), the imaging gate masks out untrained imaging noise cleanly while preserving full `.dcm`, `.nii/.nii.gz`, `.png`, and `.jpg` preprocessing readiness (`prepare_imaging_tensor`).
4. **Interactive Gradio Clinical UI (`clinical_cvd/app.py`) & Google Colab Notebook (`notebooks/Clinical_CVD_Indian_Multimodal_Colab.ipynb`).**

---

## Project Structure

- `clinical_cvd/config.py` — Dataset schema, clinical groupings, physiological bounds, and training hyperparameters.
- `clinical_cvd/data_loader.py` — Mendeley Data public API downloader (`10.17632/dzz48mvjht.1`), schema validation, and stratified train/test splitting.
- `clinical_cvd/features.py` — Leakage-safe preprocessing and clinical feature engineering (`hr_reserve_ratio`, `bp_age_index`, `metabolic_risk_flag`).
- `clinical_cvd/tabular_models.py` — Stratified 5-fold CV benchmarking (Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM), clinical sensitivity-targeted thresholding, and permutation explainability.
- `clinical_cvd/multimodal.py` — PyTorch modality-gated tabular + CT/MRI network and DICOM/NIfTI/PNG loader.
- `clinical_cvd/report_parser.py` — Hospital report text & dictionary normalizer.
- `clinical_cvd/train.py` — Reproducible CLI training entrypoint.
- `clinical_cvd/app.py` — Gradio web demo.
- `notebooks/Clinical_CVD_Indian_Multimodal_Colab.ipynb` — End-to-end Google Colab notebook.
- `tests/test_pipeline.py` — Unit tests for parser, preprocessing, and multimodal masking.
- `SUBMISSION_REPORT.md` — Technical and provenance summary for academic/project submission.

---

## Quick Start in Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/Clinical_CVD_Indian_Multimodal_Colab.ipynb`.
2. In the Colab file sidebar, upload `clinical_cvd_bundle.zip` (provided in this folder) and run `!unzip -q clinical_cvd_bundle.zip` in a top cell, or upload the `clinical_cvd/` folder directly.
3. Run all cells top-to-bottom:
   - Cell 2 automatically downloads `Cardiovascular_Disease_Dataset.csv` from Mendeley Data (`10.17632/dzz48mvjht.1`), with an interactive upload fallback if needed.
   - Cell 4 trains and benchmarks both `full` and `non_invasive` clinical models plus the PyTorch multimodal tabular branch.
   - Cell 7 launches an interactive Gradio Clinical UI link.

## Local Python Execution

If running locally with Python 3.10+:

```bash
pip install -r requirements.txt
python -m clinical_cvd.train --output-dir artifacts
pytest tests/test_pipeline.py
```

---

## Clinical & Data Provenance Disclaimer

- **Strict Indian Dataset Policy:** Only the Indian multispecialty hospital dataset (`10.17632/dzz48mvjht.1`) is used for training. Public open-access Indian cardiac CT/MRI datasets (such as **ICADD**, `medRxiv 2023.05.13.23289934`, or **ICMR NHRDR**) are restricted-access and require institutional/ethics approval; therefore, no synthetic or non-Indian scans are mixed into training.
- **Not a Medical Device:** This software is a research and clinical decision-support prototype and must not be used for standalone clinical diagnosis without physician oversight.
