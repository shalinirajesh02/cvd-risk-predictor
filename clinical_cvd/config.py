"""Configuration, dataset schema, and clinical reference thresholds."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


MENDELEY_DATASET_ID = "dzz48mvjht"
MENDELEY_DATASET_VERSION = 1
MENDELEY_DOI = "10.17632/dzz48mvjht.1"
MENDELEY_API_FILES_URL = (
    f"https://data.mendeley.com/public-api/datasets/{MENDELEY_DATASET_ID}"
)
DATASET_FILENAME = "Cardiovascular_Disease_Dataset.csv"

ID_COLUMN = "patientid"
TARGET_COLUMN = "target"

# Exact column names from Cardiovascular_Disease_Dataset.csv (10.17632/dzz48mvjht.1)
EXPECTED_COLUMNS: List[str] = [
    "patientid",
    "age",
    "gender",
    "restingBP",
    "serumcholestrol",
    "fastingbloodsugar",
    "chestpain",
    "restingelectro",
    "maxheartrate",
    "exerciseangina",
    "oldpeak",
    "slope",
    "noofmajorvessels",
    "target",
]

# Raw Mendeley CSV header typos normalized on load
COLUMN_ALIASES: Dict[str, str] = {
    "restingrelectro": "restingelectro",
    "exerciseangia": "exerciseangina",
}

# Feature groupings aligned with hospital workflows
BLOOD_LAB_FEATURES: List[str] = [
    "serumcholestrol",
    "fastingbloodsugar",
]

CLINICAL_VITAL_FEATURES: List[str] = [
    "age",
    "gender",
    "restingBP",
    "chestpain",
    "maxheartrate",
    "exerciseangina",
]

CARDIAC_DIAGNOSTIC_FEATURES: List[str] = [
    "restingelectro",
    "oldpeak",
    "slope",
    "noofmajorvessels",
]

NUMERIC_FEATURES: List[str] = [
    "age",
    "restingBP",
    "serumcholestrol",
    "maxheartrate",
    "oldpeak",
]

CATEGORICAL_FEATURES: List[str] = [
    "chestpain",
    "restingelectro",
    "slope",
]

BINARY_FEATURES: List[str] = [
    "gender",
    "fastingbloodsugar",
    "exerciseangina",
]

# Non-invasive screening subset (excludes fluoroscopy-derived noofmajorvessels)
NON_INVASIVE_EXCLUDED: List[str] = ["noofmajorvessels"]

CHEST_PAIN_LABELS: Dict[int, str] = {
    0: "Typical Angina",
    1: "Atypical Angina",
    2: "Non-anginal Pain",
    3: "Asymptomatic",
}

RESTING_ECG_LABELS: Dict[int, str] = {
    0: "Normal",
    1: "ST-T Wave Abnormality",
    2: "Left Ventricular Hypertrophy",
}

SLOPE_LABELS: Dict[int, str] = {
    0: "Unsloping / Unspecified",
    1: "Upsloping",
    2: "Flat",
    3: "Downsloping",
}

# Plausible physiological bounds for hospital data validation
PHYSIOLOGICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (18.0, 110.0),
    "restingBP": (60.0, 260.0),
    "serumcholestrol": (70.0, 700.0),
    "maxheartrate": (40.0, 230.0),
    "oldpeak": (0.0, 10.0),
}


@dataclass
class TrainingConfig:
    """Configuration for model training and evaluation."""

    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 5
    screening_recall_target: float = 0.90
    tabular_embed_dim: int = 64
    imaging_embed_dim: int = 64
    fusion_hidden_dim: int = 64
    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    feature_sets: List[str] = field(
        default_factory=lambda: ["full", "non_invasive"]
    )
