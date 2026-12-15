# HeartGuard AI — Heart Disease Prediction Using Machine Learning

**Growfinix Machine Learning Internship Project**  
Repository Target: `Growfinix-Machine-Learning-Internship/HeartGuard-AI`

---

## 1. Project Introduction

**HeartGuard AI** is a modular, end-to-end machine learning and interactive healthcare analytics application built to estimate heart disease risk signals from structured clinical attributes. Engineered with strict separation of concerns, leakage-free scikit-learn preprocessing pipelines, cross-validated classification models, and a multi-page Streamlit dashboard, the project demonstrates production-grade ML architecture for clinical decision-support exploration.

---

## 2. Problem Statement

Cardiovascular diseases remain a leading cause of global morbidity and mortality. Early risk screening often relies on combining multiple demographic, resting physiological, and exercise-stress indicators rather than any single biomarker. In machine learning workflows for healthcare tabular data, naive preprocessing (such as fitting scalers or imputers before train-test splitting) introduces data leakage, while relying solely on classification accuracy hides clinically critical false negatives. HeartGuard AI addresses both challenges by building a leakage-free pipeline and evaluating models using sensitivity-aware metrics alongside an accessible analytical interface.

---

## 3. Objectives

1. Acquire and audit the genuine **UCI Cleveland Heart Disease** dataset without fabricating or altering source records.
2. Perform comprehensive exploratory data analysis (EDA) with static (Matplotlib/Seaborn) and interactive (Plotly) visualizations.
3. Engineer a reproducible, leakage-free scikit-learn `ColumnTransformer` and `Pipeline` preprocessing workflow fitted strictly on training partitions.
4. Train, tune via 5-fold Stratified Cross-Validation, and serialize **Logistic Regression** and **Support Vector Machine (SVM)** pipelines with Joblib.
5. Benchmark both models on an untouched held-out test set using Accuracy, Precision, Recall, F1-Score, Confusion Matrices, and ROC-AUC.
6. Deliver a responsive, multi-page **Streamlit** healthcare analytics dashboard with strict input validation, graceful error handling, and transparent prediction explanations.

---

## 4. Dataset Source

- **Repository:** UCI Machine Learning Repository — *Heart Disease* Dataset (ID: 45)  
  URL: https://archive.ics.uci.edu/dataset/45/heart+disease
- **Selected Subset:** Cleveland Clinic Foundation (`data/raw/processed.cleveland.data`)  
  Data URL: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data  
  Metadata URL: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/heart-disease.names
- **Principal Investigator:** Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach & Cleveland Clinic Foundation)
- **Donor:** David W. Aha (July 1988)

---

## 5. Dataset Description

- **Dimensions:** `303` patient records × `14` attributes (`13` clinical predictors + `1` target `num`)
- **Missing Values:** `6` total cells originally encoded as `?` (`ca`: `4`, `thal`: `2`)
- **Duplicate Records:** `0` exact duplicate rows
- **Target Variable (`num` -> Binary `target`):**
  - Raw UCI `num` grades: `{0: 164, 1: 55, 2: 36, 3: 35, 4: 13}`
  - Binary formulation: `0` = `< 50%` diameter narrowing (`164` patients, `54.13%`) vs. `1` = `> 50%` diameter narrowing (`139` patients, `45.87%`)

| Feature | Type | Clinical Description |
| --- | --- | --- |
| `age` | Continuous | Patient age in years (`29`–`77`, mean `54.44`) |
| `sex` | Binary | Biological sex (`1` = male, `0` = female) |
| `cp` | Nominal | Chest pain type (`1` = typical angina, `2` = atypical angina, `3` = non-anginal pain, `4` = asymptomatic) |
| `trestbps` | Continuous | Resting blood pressure on admission in mm Hg (`94`–`200`, mean `131.69`) |
| `chol` | Continuous | Serum cholesterol in mg/dl (`126`–`564`, mean `246.69`) |
| `fbs` | Binary | Fasting blood sugar `> 120` mg/dl (`1` = true, `0` = false) |
| `restecg` | Nominal | Resting ECG (`0` = normal, `1` = ST-T abnormality, `2` = left ventricular hypertrophy) |
| `thalach` | Continuous | Maximum heart rate achieved in bpm (`71`–`202`, mean `149.61`) |
| `exang` | Binary | Exercise-induced angina (`1` = yes, `0` = no) |
| `oldpeak` | Continuous | Exercise-induced ST depression relative to rest (`0.0`–`6.2`, mean `1.04`) |
| `slope` | Nominal/Ordinal | Slope of peak exercise ST segment (`1` = upsloping, `2` = flat, `3` = downsloping) |
| `ca` | Discrete | Number of major vessels (`0`–`3`) colored by fluoroscopy |
| `thal` | Nominal | Thallium stress test result (`3` = normal, `6` = fixed defect, `7` = reversible defect) |

---

## 6. Technology Stack

- **Language:** Python `3.13.14`
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning & Serialization:** `scikit-learn`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`, `plotly`
- **Web Dashboard:** `streamlit`
- **Notebooks & Testing:** `jupyter`, `pytest`

---

## 7. Preprocessing Methodology

Implemented in `src/preprocessing.py` with strict **data leakage prevention**:

1. **Duplicate & Target Processing:** Exact duplicate checks (`0` found) and conversion of UCI `num` (`0..4`) into binary `target` (`0`/`1`), while retaining `NaN` values prior to splitting.
2. **Outlier Inspection (No Artificial Removal):** IQR (`1.5 * IQR`) analysis identified clinical extremes (`trestbps`: `9`, `chol`: `5`, `thalach`: `1`, `oldpeak`: `5`); all valid physiological records were preserved.
3. **Stratified Train-Test Split:** `80%` training (`n = 242`, positive rate `0.4587`) / `20%` untouched test (`n = 61`, positive rate `0.4590`) using `random_state=42`.
4. **ColumnTransformer & Pipeline (`22` transformed features):**
   - **Numeric (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`)**: `SimpleImputer(strategy="median")` + `StandardScaler()`.
   - **Binary (`sex`, `fbs`, `exang`)**: `SimpleImputer(strategy="most_frequent")`.
   - **Nominal Categorical (`cp`, `restecg`, `slope`, `thal`)**: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
5. **Fold-Safe Fitting:** All transformers are fitted **only on training data** (inside each CV fold during tuning and on `X_train` for final serialization).

---

## 8. Algorithms Used

Implemented in `src/train.py` using 5-fold `StratifiedKFold` `GridSearchCV` (`refit="roc_auc"`, `random_state=42`):

- **Model 1 — Logistic Regression (`models/logistic_regression_model.pkl`)**  
  Complete `Pipeline(preprocessor, LogisticRegression)` tuned over `C`, `solver`, and `class_weight`.  
  Best hyperparameters: `C=1.0`, `solver="lbfgs"`, `class_weight="balanced"`.  
  5-Fold CV: `ROC-AUC = 0.9082 (+/- 0.0184)`, `Accuracy = 0.8594`, `F1 = 0.8444`.
- **Model 2 — Support Vector Machine (`models/svm_model.pkl`)**  
  Complete `Pipeline(preprocessor, SVC(probability=True))` tuned over `C`, `kernel`, `gamma`, and `class_weight`.  
  Best hyperparameters: `kernel="linear"`, `C=0.1`, `gamma="scale"`, `class_weight=None`.  
  5-Fold CV: `ROC-AUC = 0.9036 (+/- 0.0237)`, `Accuracy = 0.8551`, `F1 = 0.8313`.

---

## 9. Model Evaluation Results

Evaluated strictly on the **untouched held-out test set** (`n = 61`: `33` No Disease, `28` Heart Disease):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (`TN, FP, FN, TP`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.8689` | `0.8125` | `0.9286` | `0.8667` | `0.9578` | `27, 6, 2, 26` |
| **Support Vector Machine (SVM)** | `0.8525` | `0.7879` | `0.9286` | `0.8525` | `0.9556` | `26, 7, 2, 26` |

### Key Analytical Findings

- **Best Performing Model:** **Logistic Regression** leads slightly across test `ROC-AUC` (`0.9578` vs. `0.9556`), `Accuracy` (`0.8689` vs. `0.8525`), `Precision` (`0.8125` vs. `0.7879`), and `F1-Score` (`0.8667` vs. `0.8525`), with identical `Recall` (`0.9286`, `26/28` positive cases detected, `2` false negatives).
- **Generalization & Overfitting:** Held-out test scores match or slightly exceed 5-fold CV averages, indicating no overfitting on this split.
- **Why Accuracy Alone Is Insufficient:** Healthcare screening has asymmetric error costs (false negatives miss potential disease). Sensitivity (**Recall**), **Precision**, **F1-Score**, the full **Confusion Matrix**, and **ROC-AUC** must all be reviewed together.

---

## 10. Installation Instructions

```powershell
git clone https://github.com/<your-username>/Growfinix-Machine-Learning-Internship.git
cd Growfinix-Machine-Learning-Internship/HeartGuard-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## 11. Execution Instructions

```powershell
# 1. Run preprocessing pipeline (generates processed splits & preprocessor artifact)
python -c "from src.preprocessing import run_preprocessing_pipeline; run_preprocessing_pipeline(save_outputs=True)"

# 2. Train and serialize Logistic Regression and SVM pipelines
python -m src.train

# 3. Evaluate both models on the untouched test set and export charts/metrics
python -m src.evaluation

# 4. Run automated QA test suite
python -m pytest tests -v

# 5. Launch the Streamlit application
python -m streamlit run app.py
```

---

## 12. Screenshots

### Application Interface (`screenshots/`)

| Home Dashboard | Patient Information |
| :---: | :---: |
| ![Home Dashboard](screenshots/01_home_dashboard.png) | ![Patient Information](screenshots/02_patient_information.png) |

| Prediction & Explanations | Model Performance |
| :---: | :---: |
| ![Prediction Page](screenshots/03_prediction_page.png) | ![Model Performance](screenshots/04_model_performance.png) |

| About & Responsible AI Scope |
| :---: |
| ![About Page](screenshots/05_about_page.png) |

### Key Evaluation Charts (`assets/charts/`)

- [Logistic Regression Confusion Matrix](assets/charts/14_lr_confusion_matrix.png)
- [SVM Confusion Matrix](assets/charts/15_svm_confusion_matrix.png)
- [Model Comparison Chart](assets/charts/16_model_comparison.png)
- [ROC Curve Comparison](assets/charts/17_roc_curve_comparison.png)

---

## 13. Project Structure

```text
HeartGuard-AI/
├── .streamlit/
│   └── config.toml                 # Custom light healthcare theme (navy/teal/cyan)
├── app.py                          # 5-page Streamlit web application entry point
├── config.py                       # Centralized paths, schema, and constants
├── requirements.txt                # Project Python dependencies
├── README.md                       # Complete project documentation
├── .gitignore                      # Git exclusion rules (venvs, caches, secrets, binaries)
├── data/
│   ├── raw/
│   │   ├── processed.cleveland.data
│   │   └── heart-disease.names
│   └── processed/
│       ├── heart_train_processed.csv
│       └── heart_test_processed.csv
├── notebooks/
│   └── heart_disease_analysis.ipynb # Executed EDA & preprocessing notebook
├── models/
│   ├── logistic_regression_model.pkl
│   ├── svm_model.pkl
│   ├── preprocessor.joblib
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Dataset loading & schema inspection
│   ├── preprocessing.py            # Cleaning, splitting & ColumnTransformer pipeline
│   ├── visualization.py            # Matplotlib, Seaborn & Plotly chart builders
│   ├── train.py                    # Stratified CV GridSearchCV training & persistence
│   ├── evaluation.py               # Held-out evaluation & metric/chart export
│   └── prediction.py               # Input validation, inference & linear explanations
├── assets/
│   └── charts/                     # 17 exported EDA & evaluation visualizations
├── screenshots/                    # 5 live Streamlit UI screenshots
└── tests/
    ├── conftest.py
    ├── test_data_loader.py
    ├── test_preprocessing.py
    ├── test_visualization.py
    ├── test_train.py
    ├── test_evaluation.py
    ├── test_prediction.py
    └── test_app.py
```

---

## 14. Limitations

- **Sample Size & Demographics:** The UCI Cleveland dataset contains `303` patients (`61` held-out test records) collected from a single clinical center in 1988, limiting statistical power and contemporary demographic generalizability.
- **Binary Target Simplification:** Angiographic severity grades (`1`–`4`) are collapsed into binary presence vs. absence, which omits disease severity stratification.
- **No External Validation:** Models have not been evaluated on independent, multi-center, modern clinical cohorts.

---

## 15. Medical Disclaimer

**HeartGuard AI is strictly an educational and machine learning research prototype.** Predictions represent statistical patterns learned from historical tabular data and **must never be treated as a confirmed medical diagnosis** or used to make clinical treatment decisions. Always consult a qualified healthcare professional for medical evaluation and diagnosis.
