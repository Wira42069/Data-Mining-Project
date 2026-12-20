# Telecom Customer Churn Classification

COMP6140001 Data Mining – Final Project (BINUS University, 2026/2027)

We build and compare classification models that predict which telecom customers will churn,
using the IBM Telco Customer Churn sample dataset, and follow the full
**Knowledge Discovery in Databases (KDD)** process: selection, preprocessing,
transformation, data mining and interpretation/evaluation. The final model outputs calibrated
probabilities, is explained with SHAP, is checked for fairness, and is served in a Streamlit app.

**Live demo:** see the Streamlit Community Cloud link in the repository description
(the first visit after a quiet period takes about a minute to wake up).

## Results at a glance

| | |
|---|---|
| Data | 7,043 customers, 26.5% churn; stratified split 60% train (4,225) / 20% validation (1,409) / 20% test (1,409) |
| Models compared | 11 variants: 6 models × {original data, class weights}, tuned with 5-fold CV on the training split |
| Primary metric | PR-AUC (average precision), frozen before tuning |
| Best CV PR-AUC | XGBoost + original data 0.699; Random Forest + class weights 0.694; Logistic Regression 0.689 |
| Selected model | **Random Forest + class weights** (within the 0.005 near-tie margin of XGBoost; the frozen rule prefers the more interpretable model) |
| Test PR-AUC / ROC-AUC | **0.666** (95% CI 0.612–0.714) / **0.854** (0.833–0.873); random ranking = 0.265 |
| Test F1 / precision / recall | **0.625** / 57.1% / 69.0% at the F1-optimal threshold 0.382 (chosen on validation) |
| Calibration (test) | ECE 0.014, Brier 0.133, slope 0.99: a predicted 40% really means about 40% |
| Lift | the riskiest 20% of test customers contain 50% of all churners (2.5× random) |
| Strongest drivers (SHAP groups) | Contract 32%, Services 31%, Tenure & total charges 20%, Partner & dependents 12% |
| Fairness | no significant precision or recall gap between men and women (p ≥ 0.12) or by senior status (p ≥ 0.06) |

On the test split, the untuned Logistic Regression benchmark reaches PR-AUC 0.661, so tuning
and model choice add little on this dataset: the signal is mostly linear and well captured by
a simple model. We report this openly.

## Quick start

Requirements: Python 3.10+ and about 2 GB of free memory.

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_all.py          # all stages, about 25 minutes with CHURN_N_JOBS=1
streamlit run app/streamlit_app.py # demo at http://localhost:8501
python -m pytest                   # 75 automated tests, under a minute
```

`requirements-lock.txt` lists the exact package versions that produced the results in `reports/`.
`run_all.py` downloads the dataset from Kaggle if `data/raw/Telco_customer_churn.xlsx` is
missing (see `data/README.md`). Stage 03 caches every tuned variant in `models/cv_cache/`, so an
interrupted run resumes (`--from 3`); `--refreeze --fresh` re-runs everything from scratch. With
more free memory, set `CHURN_N_JOBS=4` (default 2) to use more CPU cores.

## Architecture

```
Raw Excel (7,043 × 33)
  └─ 01 Selection & cleaning ── drop 4 leakage columns, IDs/location, Monthly Charges (collinear),
  │                              Gender / Senior Citizen (kept only for the fairness check) → 16 inputs
  └─ 02 Stratified 60/20/20 split + baselines + FROZEN protocol (metric, tie rule, threshold rule)
       ├─ Train 60% ── 03 Pipeline per CV fold: engineered features → scale + one-hot → classifier
       │                  11 variants tuned by random search, ranked by CV PR-AUC
       ├─ Validation 20% ── 04 Platt calibration + F1-optimal decision threshold
       └─ Test 20% ── 04 scored ONCE: PR-AUC, ROC-AUC, F1, calibration, bootstrap 95% CIs
  └─ 05 Grouped SHAP explanations      └─ 06 Fairness: Gender / Senior Citizen      └─ Streamlit app
```

| Stage | Script | KDD stage | Output |
|---|---|---|---|
| 00 | `scripts/00_download_data.py` | Selection | `data/raw/Telco_customer_churn.xlsx` (checksum verified) |
| 01 | `scripts/01_explore_data.py` | Selection / Preprocessing | data-quality report, EDA figures |
| 02 | `scripts/02_baseline_and_freeze.py` | Evaluation design | 60/20/20 split, baselines, `reports/frozen_criteria.json` |
| 03 | `scripts/03_compare_models.py` | Transformation / Data mining | CV comparison of 11 variants, best hyperparameters |
| 04 | `scripts/04_select_and_test.py` | Evaluation | selection, validation calibration and threshold, one-time test evaluation |
| 05 | `scripts/05_explain_model.py` | Interpretation | grouped SHAP importance, segments, two hypothetical profiles, `models/shap_background.npz` |
| 06 | `scripts/06_sensitive_feature_check.py` | Evaluation | Gender / Senior Citizen ablation and subgroup tests |
| — | `app/streamlit_app.py` | Interpretation (use) | interactive app |

Key design choices:

* **No leakage.** Churn Value, Churn Score, CLTV and Churn Reason encode the outcome and are
  dropped. Feature engineering, scaling and encoding sit inside one scikit-learn pipeline that is
  refitted on every training fold. Validation is used only for calibration and the threshold;
  test is used once, at the end.
* **Feature selection.** Monthly Charges is left out because the services explain it almost
  exactly (R² = 0.999 on the training split). Gender and Senior Citizen are not model inputs;
  adding them back changes CV PR-AUC by at most 0.003 (stage 06).
* **Feature engineering.** Two columns are computed from the 16 inputs inside the pipeline:
  *Add-on Count* (0–6 internet add-ons) and *New Customer* (tenure ≤ 6 months).
* **Imbalance.** 26.5% churners. Accuracy is misleading (predicting "nobody churns" scores
  73.5%), so models are ranked by PR-AUC. Each model is tried with and without class weights.
* **Frozen protocol.** Metric, near-tie margin (0.005), tie-break order (most interpretable first),
  calibration rule and threshold rule were written to `reports/frozen_criteria.json` before any
  model was tuned.
* **Calibrated output.** Platt scaling fitted on the validation split; the High-risk threshold
  is the F1-optimal probability on validation. Medium risk starts at the average churn rate.

## Repository layout

```
src/                    reusable modules
  config.py             paths, column lists, seeds, evaluation settings
  data.py               load, clean, select, 60/20/20 split (KDD 1-2)
  features.py           engineered features, scaling + one-hot encoding (KDD 3)
  models.py             model zoo, imbalance strategies, search spaces (KDD 4)
  metrics.py            scorers, F1-optimal threshold, bootstrap CIs, calibration, z-test
  selection.py          the frozen model-selection rule
  final_model.py        calibrated ChurnRiskModel used by the app
  explain.py            SHAP wrapper: sums one-hot columns per attribute and per group (KDD 5)
  scoring.py            app logic: read / validate customer files, score
  profiles.py           two hypothetical customers for examples
  plots.py, utils.py    chart style, helpers
scripts/                numbered pipeline stages + run_all.py
tests/                  automated tests (pytest)
app/                    Streamlit app, its requirements, 25 hypothetical customers
reports/                figures, tables, frozen protocol, test results
models/                 split indices, best hyperparameters, final model, SHAP background
docs/                   demo video script
deliverables/           proposal, slides, screenshots
```

## Demo app

* **Score one customer** – enter the 16 attributes (or start from a hypothetical profile) and get
  the calibrated churn probability, the High / Medium / Low label and the grouped SHAP risk drivers.
* **Score a customer list** – upload a CSV or Excel file. Every column and value is checked
  against the training data, and errors name the rows to fix. The scored list shows each
  customer's probability, risk label and top risk driver, plus the expected number of churners
  (sum of calibrated probabilities), and can be downloaded.
* **Model evaluation** – test metrics with 95% confidence intervals, the baselines, the
  cross-validation table of all variants, and the main figures.

Streamlit Community Cloud installs `app/requirements.txt` and reads the trained model from
`models/`; the raw dataset is never needed or shipped.

## Tests

`python -m pytest` runs 75 checks: data cleaning and the leakage guard, the saved 60/20/20 split,
the engineered features, the one-hot column bookkeeping behind the SHAP groups, every model variant
on toy data, the F1 threshold, bootstrap intervals and calibration metrics, the selection rule,
SHAP additivity (base value + group contributions = model output), the saved model's risk bands
and demographic independence, the app's file reading and validation, and an end-to-end run on
synthetic data.

## Limitations

* The data describes a **fictional** company in one quarter; there are no timestamps, so the model
  classifies a snapshot rather than forecasting future churn.
* The test split has 374 churners, so the metrics carry real uncertainty (see the CIs).
* Ranking quality is lower for senior citizens (test ROC-AUC 0.78 vs 0.86); seniors are flagged
  more often because their churn rate is higher (44% vs 23%).
* SHAP shows what the model relies on, not what causes churn.

## Data and licence

Neither IBM nor Kaggle states a licence that clearly allows redistribution, so the dataset is not
included; the download script fetches it from the public Kaggle page. No individual customer rows
are shown in this repository.

## AI assistance

An AI assistant (Claude, Anthropic) was used for code, experiments and document drafts, working
from the group's proposal.
