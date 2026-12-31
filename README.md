# HouseWise — Intelligent House Price Prediction System

> **Historical Dataset Notice:** HouseWise is an educational machine learning application trained on the historical **Ames Housing dataset** (residential property sales in Ames, Iowa, USA from **2006–2010**). All estimates reflect historical patterns only and do **not** represent current real-estate market values, formal appraisals, financial advice, or guaranteed selling prices.

---

## 1. Project Overview

**HouseWise** is an end-to-end property valuation and analytics platform built with Python, Scikit-learn, Plotly, and Streamlit. Rather than presenting a basic regression notebook, HouseWise integrates a reproducible, leakage-safe machine learning pipeline, cross-validated model selection, statistically calibrated prediction intervals, mathematically exact linear explainability, and a modular CSV / Excel / PDF reporting engine inside a cohesive web application.

### Problem Statement
Estimating residential property prices reliably requires balancing structural attributes (size, room count, basement, garage), material quality, age, and neighborhood location — while also communicating model uncertainty and avoiding misleading point-estimate claims.

### Project Objectives
- Explore, clean, and validate a genuine residential housing dataset.
- Train and evaluate **Linear Regression** as the mandatory baseline alongside **Ridge Regression** and **Random Forest Regressor** using strict cross-validation.
- Persist the fitted preprocessing and model pipelines cleanly with `joblib`.
- Provide an interactive, portfolio-quality Streamlit application with explainable single-property estimates, What-If analysis, property exploration, model diagnostics, batch CSV prediction, and downloadable reports.
- Maintain automated test coverage and clean GitHub readiness.

---

## 2. Key Features

- **Executive Overview:** Real historical dataset KPIs (`1,460` properties), sale-price distribution, neighborhood price rankings, quality/area relationships, and live model scorecards.
- **Intelligent Price Predictor:** 18 validated property inputs, model selector (defaulting to the CV-selected model), prominent valuation card with **80% and 90% CV-calibrated estimated ranges**, model-appropriate explanations, interactive **What-If Analysis**, session **Prediction History**, and instant individual report downloads.
- **Property Explorer:** Searchable, filterable historical records (neighborhood, price, living area, quality), interactive Plotly distributions, and **two-property side-by-side comparison** supporting both historical properties and session predictions.
- **Model Intelligence:** Separate tables clearly distinguishing **5-fold training cross-validation metrics** from **untouched final test-set evaluation**, interactive diagnostic plots (**Actual vs. Predicted**, **Residuals vs. Predicted**, **Residual Distribution**), global Random Forest feature importances, and standardized linear coefficients.
- **Batch Prediction:** Sample CSV template download, CSV upload, schema & row-level validation (separating valid and rejected records with reasons), batch summary KPIs, 80% & 90% ranges, and multi-property exports.
- **Reports & Exports:** Modular `src/reporting/` engine generating UTF-8-SIG **CSV**, professionally styled 4-sheet **Excel (`.xlsx`)**, and branded multi-page **PDF** reports (with running headers/footers, `Page X of Y`, computed insights, and historical disclaimers).

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python (`3.14.0` verified) |
| Data & ML | `pandas`, `numpy`, `scikit-learn`, `joblib` |
| Web UI & Charts | `streamlit`, `plotly` |
| Reporting & Export | `openpyxl` (Excel), `reportlab` (PDF) |
| Testing | `pytest` (including Streamlit `AppTest`) |

---

## 4. Dataset Source & Description

- **Source:** OpenML `house_prices` (version 1), loaded reproducibly via `sklearn.datasets.fetch_openml` (originally compiled by **Dean De Cock**, *Journal of Statistics Education*, 2011).
- **Dimensions:** `1,460` rows × `81` columns (`Id` + `79` explanatory features + target `SalePrice`).
- **Duplicates:** `0` full duplicates and `0` duplicates excluding `Id`.
- **Target (`SalePrice`):** USD sale price — `0` missing; Min **\$34,900**, Median **\$163,000**, Mean **\$180,921.20**, Max **\$755,000**, Std **\$79,442.50**.
- **Curated Modeling Features (`18` genuine Ames columns, zero missing values in source data):**
  - **Numeric (14):** `LotArea`, `OverallQual`, `OverallCond`, `YearBuilt`, `YearRemodAdd`, `TotalBsmtSF`, `GrLivArea`, `FullBath`, `HalfBath`, `BedroomAbvGr`, `TotRmsAbvGrd`, `Fireplaces`, `GarageCars`, `GarageArea`.
  - **Categorical (4):** `Neighborhood`, `HouseStyle`, `KitchenQual`, `ExterQual`.

### Dataset Limitations
- Covers **historical 2006–2010 residential transactions** in a single U.S. city (**Ames, Iowa**).
- Does not account for post-2010 inflation, interest-rate cycles, regional market differences, renovations after sale, or non-structural factors (schools, walkability, macroeconomic shifts).

---

## 5. Machine Learning Architecture & Integrity

### Preprocessing Pipeline (`src/preprocessing.py`)
All preprocessing is built with `ColumnTransformer` + `Pipeline` and fitted **strictly inside training folds**:
- **Numeric features:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical features:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Zero exact linear duplicates:** Composite sums such as `TotalSF` are intentionally excluded alongside raw components to keep OLS coefficients well-behaved and directly interpretable.

### Training, Selection & Evaluation Results
- **Split:** `80%` train (`1,168` rows) / `20%` untouched test (`292` rows), `random_state=42`.
- **Model selection criterion:** Lowest mean **5-fold cross-validation RMSE** computed strictly on `X_train`. The final test set remained untouched until final evaluation.

#### 5-Fold Cross-Validation Results (Training Set Only — Selection Stage)
| Model | CV MAE (Mean ± Std) | CV RMSE (Mean ± Std) | CV R² (Mean ± Std) | Role |
|---|---:|---:|---:|---|
| **Linear Regression** | \$20,143.18 ± \$555.70 | \$33,596.88 ± \$5,513.06 | 0.8080 ± 0.0519 | Mandatory Baseline |
| **Ridge Regression** (`alpha=5.0`) | \$19,900.20 ± \$489.13 | \$33,540.25 ± \$5,889.51 | 0.8084 ± 0.0559 | Regularized Linear Comparison |
| **Random Forest Regressor** (`n_estimators=200`) | **\$18,569.51 ± \$1,019.45** | **\$31,290.52 ± \$5,569.59** | **0.8311 ± 0.0577** | **CV-Selected Model** |

#### Final Untouched Test-Set Evaluation (292 Held-Out Properties)
| Model | Role | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|
| **Random Forest Regressor** | **Selected Model** | **\$17,487.10** | **\$27,785.71** | **0.8993** |
| Linear Regression | Mandatory Baseline Reference | \$19,656.68 | \$32,915.42 | 0.8588 |
| Ridge Regression | Comparison Reference | \$19,772.90 | \$33,094.26 | 0.8572 |

### Prediction Interval Methodology
- Derived strictly from **out-of-fold 5-fold CV training residuals** (`y_true - y_pred`; final test errors excluded).
- Selected **Random Forest** offsets:
  - **80% range** (10th–90th residual pct): `[−$23,855.58, +$27,034.76]`
  - **90% range** (5th–95th residual pct): `[−$36,419.05, +$41,814.37]`
- Clearly presented as historical error-based uncertainty bands, not guaranteed valuations.

### Explainability Methodology
- **Global coefficients (`get_linear_coefficients_table`):** Fitted standardized numeric coefficients (USD per +1 std dev) and one-hot categorical coefficients.
- **Global feature importance (`get_feature_importance_table`):** Impurity-based importance sums for Random Forest vs. `|coef_|` sums for linear models, clearly labeled.
- **Exact per-prediction linear breakdown (`explain_linear_prediction`):** Transforms the input with the fitted pipeline, multiplies by exact `coef_`, groups one-hot terms back to original features, and reconciles `intercept + sum(contributions) == predicted_price` (verified to `< $0.0001` in `pytest`). When Random Forest is selected, the app displays Random Forest's global importance separately from the paired Linear Regression breakdown, explicitly labeled as a linear reference.

---

## 6. Project Architecture

```text
Housewise/
├── .streamlit/
│   └── config.toml              # Plum/ivory theme & sidebar navigation config
├── app/
│   ├── main.py                  # Streamlit entry point & navigation shell
│   ├── styles.py                # Custom CSS theme & Plotly figure styling
│   ├── components.py            # Cached loaders, KPI/valuation cards & helpers
│   └── pages/
│       ├── overview.py          # Module 1: Executive Overview
│       ├── predictor.py         # Module 2: Intelligent Predictor, What-If & History
│       ├── explorer.py          # Module 3: Property Explorer & 2-Property Comparison
│       ├── intelligence.py      # Module 4: Model Intelligence & Diagnostics
│       ├── batch.py             # Module 5: Batch CSV Prediction & Validation
│       └── reports.py           # Module 6: Unified CSV / Excel / PDF Export Center
├── src/
│   ├── config.py                # Paths, constants, feature lists & disclaimer
│   ├── data_loader.py           # OpenML Ames fetch, CSV cache & inspection
│   ├── preprocessing.py         # Cleaning & leakage-safe ColumnTransformer
│   ├── train.py                 # 5-fold CV selection, evaluation & artifact saving
│   ├── predict.py               # Validation, prediction, intervals & explainability
│   └── reporting/
│       ├── __init__.py
│       ├── data_prep.py         # Report validation, stats & factual insights
│       ├── csv_report.py        # UTF-8-SIG CSV generator
│       ├── excel_report.py      # 4-sheet styled openpyxl workbook generator
│       └── pdf_report.py        # Multi-page branded ReportLab PDF generator
├── tests/
│   ├── test_preprocessing.py    # Data cleaning & pipeline tests
│   ├── test_predict.py          # Artifacts, validation, intervals & explainability tests
│   ├── test_reports.py          # CSV, Excel, PDF & error-handling tests
│   └── test_app_integration.py  # Streamlit AppTest checks across all 6 modules
├── artifacts/                   # Generated locally by `python -m src.train` (*.joblib gitignored)
├── data/raw/                    # Generated locally by `python -m src.data_loader` (gitignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 7. Installation & Running (Windows PowerShell)

### 1. Clone the Repository
```powershell
git clone <your-repository-url>
cd Housewise
```

### 2. Create & Activate a Virtual Environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Fetch the Dataset & Train Models
*(Requires internet once to download Ames Housing from OpenML; subsequent runs use the local cache.)*
```powershell
python -m src.data_loader
python -m src.train
```
This creates `data/raw/ames_housing_raw.csv` and persists the fitted pipelines and evaluation metadata inside `artifacts/`.

### 5. Launch the Streamlit Application
```powershell
streamlit run app/main.py
```

### 6. Run the Automated Test Suite
```powershell
pytest -v
```

---

## 8. Screenshots

> *Placeholders — replace with genuine screenshots captured from the running local application before final portfolio submission.*

- `Overview Dashboard`: *[Screenshot placeholder — add `docs/screenshots/overview.png`]*
- `Intelligent Price Predictor & What-If Analysis`: *[Screenshot placeholder — add `docs/screenshots/predictor.png`]*
- `Property Explorer & Two-Property Comparison`: *[Screenshot placeholder — add `docs/screenshots/explorer.png`]*
- `Model Intelligence & Residual Diagnostics`: *[Screenshot placeholder — add `docs/screenshots/intelligence.png`]*
- `Batch Prediction & Export Center`: *[Screenshot placeholder — add `docs/screenshots/batch_reports.png`]*

---

## 9. Limitations & Future Improvements

- **Historical data scope:** Retraining on newer, locally licensed property transaction data would be required for real-world current-market valuation.
- **Session-scoped history:** Prediction history is stored in Streamlit session state; adding optional SQLite persistence could retain history across restarts.
- **Conformal / quantile prediction intervals:** Future iterations could evaluate heteroscedastic (price-dependent) uncertainty bands since higher-priced homes exhibit larger dollar residuals.
- **SHAP integration:** Adding optional TreeSHAP explanations would give exact local feature attribution directly for the Random Forest model.
