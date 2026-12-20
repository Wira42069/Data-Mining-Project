"""
Central configuration for the churn project.

Every script imports its paths, column lists and experiment settings from here,
so a change made in this file applies to the whole pipeline. Nothing in this
file reads data or trains anything.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco_customer_churn.xlsx"
# Public source of the raw file (we link to it instead of re-hosting it).
DATASET_URL = "https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset"
DATASET_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/yeanzc/telco-customer-churn-ibm-dataset"
)
# Checksum of the file we used; also listed in data/README.md (a test checks that they agree).
DATASET_SHA256 = "1bcbc0ccc9b352175216979102628e579cfbde2c3ff57b005de168a433122640"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Files written by one stage and read by a later one.
SPLIT_INDEX_PATH = MODELS_DIR / "train_val_test_split.json"  # stage 02 -> 03, 04, 05, 06
FROZEN_CRITERIA_PATH = REPORTS_DIR / "frozen_criteria.json"  # stage 02 -> 03, 04
CV_RESULTS_PATH = TABLES_DIR / "cv_model_comparison.csv"     # stage 03 -> 04
BEST_PARAMS_PATH = MODELS_DIR / "best_params.json"           # stage 03 -> 04
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"         # stage 04 -> 05, app
SHAP_BACKGROUND_PATH = MODELS_DIR / "shap_background.npz"    # stage 05 -> app (no raw data needed)
TEST_RESULTS_PATH = REPORTS_DIR / "test_results.json"        # stage 04 -> app, slides

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42     # one seed for the split, the folds and the models
# Stratified 60 / 20 / 20 split:
#   train       (60%) tune and compare the models with 5-fold cross-validation
#   validation  (20%) fit the probability calibration and choose the decision threshold
#   test        (20%) touched once, at the very end, for the final numbers
VAL_SIZE = 0.20
TEST_SIZE = 0.20
N_FOLDS = 5           # stratified five-fold cross-validation (on the training part)
# Candidates per model variant in stage 03, larger for models with more settings to tune
# (Logistic Regression has 2, XGBoost 7), so no model is held back by a small search.
N_ITER_BY_MODEL = {
    "Logistic Regression": 20,
    "Decision Tree": 25,
    "KNN": 25,
    "SVM": 25,
    "Random Forest": 30,
    "XGBoost": 40,
}
N_BOOTSTRAP = 1000    # bootstrap resamples for the test-set confidence intervals
# Parallel worker processes for cross-validation. Each worker needs ~300 MB of RAM;
# raise it on a machine with more free memory (e.g. set CHURN_N_JOBS=8), or use 1.
N_JOBS = int(os.environ.get("CHURN_N_JOBS", "2"))

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
TARGET_LABEL = "Churn Label"   # "Yes" / "No" as published by IBM
TARGET = "Churn"               # 1 = churned, 0 = stayed (created in data.py)

# Removed because they leak the answer (proposal section 3, "Leakage removal").
LEAKAGE_COLUMNS = ["Churn Value", "Churn Score", "CLTV", "Churn Reason"]

# Removed because they identify a row or a place and carry no behaviour.
ID_LOCATION_COLUMNS = [
    "CustomerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
]

# ---- All 19 customer attributes kept after removing leakage, ID and location columns.
# Exploration (stage 01) and the subgroup check (stages 04 and 06) use all of them.
ALL_NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]
ALL_CATEGORICAL_FEATURES = [
    # Demographics
    "Gender", "Senior Citizen", "Partner", "Dependents",
    # Services
    "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
    "Online Backup", "Device Protection", "Tech Support", "Streaming TV",
    "Streaming Movies",
    # Account and billing
    "Contract", "Paperless Billing", "Payment Method",
]
ALL_FEATURES = ALL_NUMERIC_FEATURES + ALL_CATEGORICAL_FEATURES

# ---- Kept in the data but NOT given to the classifier.
# Monthly Charges is almost exactly the sum of the prices of the services a customer has
# (R^2 = 0.999 on the training set, checked in stage 05), so the services already carry its
# information. Gender and Senior Citizen are kept only to CHECK the model per group
# (stages 04 and 06), never to score customers.
COLLINEAR_EXCLUDED_FEATURES = ["Monthly Charges"]
SENSITIVE_FEATURES = ["Gender", "Senior Citizen"]
EXCLUDED_FEATURES = COLLINEAR_EXCLUDED_FEATURES + SENSITIVE_FEATURES

# ---- The 16 attributes the classifier uses.
NUMERIC_FEATURES = [c for c in ALL_NUMERIC_FEATURES if c not in EXCLUDED_FEATURES]
CATEGORICAL_FEATURES = [c for c in ALL_CATEGORICAL_FEATURES if c not in EXCLUDED_FEATURES]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---- Two features ENGINEERED from the 16 inputs inside the pipeline (src/features.py).
# They are recomputed from the raw columns for every customer, so they learn nothing from
# the data and cannot leak. Users of the app still type only the 16 inputs.
#   Add-on Count  number of the six internet add-ons the customer has (0-6)
#   New Customer  1 if tenure is 6 months or less (the riskiest period), else 0
INTERNET_ADDONS = ["Online Security", "Online Backup", "Device Protection",
                   "Tech Support", "Streaming TV", "Streaming Movies"]
NEW_CUSTOMER_MONTHS = 6
ENGINEERED_FEATURES = ["Add-on Count", "New Customer"]
MODEL_NUMERIC_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES  # what the scaler sees

# Attribute groups used to EXPLAIN the model (stage 05 and the demo). Total Charges is
# roughly tenure x monthly charges (r = 0.83 with tenure), so the model cannot separate the
# two effects: their SHAP values partly offset each other. Because SHAP values are
# additive, the sum over a group is an exact attribution, so explanations are reported per
# group.
SERVICE_FEATURES = [
    "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
    "Online Backup", "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies",
]
FEATURE_GROUPS = {
    "Contract": ["Contract"],
    "Tenure & total charges": ["Tenure Months", "Total Charges", "New Customer"],
    "Services": SERVICE_FEATURES + ["Add-on Count"],
    "Payment method": ["Payment Method"],
    "Paperless billing": ["Paperless Billing"],
    "Partner & dependents": ["Partner", "Dependents"],
}

# ---------------------------------------------------------------------------
# Evaluation settings (frozen in stage 02 before any model is tuned)
# ---------------------------------------------------------------------------
# Primary metric for tuning and selection: PR-AUC (average precision). Churners are only
# 26.5% of customers, so accuracy is misleading; PR-AUC measures how well the model ranks
# the minority class over all thresholds and is stable from fold to fold.
PRIMARY_METRIC = "pr_auc"

# Near-tie rule: variants within this many PR-AUC points of the best CV score count as a
# tie, and the tie goes to the easiest model to explain.
NEAR_TIE_MARGIN = 0.005

# Order used to break near-ties (most interpretable first).
INTERPRETABILITY_ORDER = [
    "Logistic Regression", "Decision Tree", "Random Forest",
    "XGBoost", "KNN", "SVM",
]
