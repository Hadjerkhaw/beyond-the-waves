<div align="center">

<img src="assets/hero_banner.png" alt="Beyond the Waves Banner" width="100%"/>

# Beyond the Waves
### *Titanic Survival Analysis & Classification — Powered by Logistic Regression*

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F2C59?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Logistic%20Regression-1B9C85?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-EDA%20%26%20Cleaning-365486?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.8893-1B9C85?style=for-the-badge)](#actual-results--metrics)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.45%25-0F2C59?style=for-the-badge)](#actual-results--metrics)

*Uncovering survival disparities on the RMS Titanic and translating passenger demographics into an interpretable probabilistic classifier.*

</div>

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [End-to-End Pipeline Architecture](#end-to-end-pipeline-architecture)
- [Dataset Description & Source](#dataset-description--source)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preprocessing & Feature Engineering](#data-preprocessing--feature-engineering)
- [Model Architecture: Logistic Regression](#model-architecture-logistic-regression)
- [Actual Results & Metrics](#actual-results--metrics)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Objectives

The sinking of the RMS *Titanic* on April 15, 1912 remains one of the most studied tabular classification benchmarks in machine learning. Rather than treating survival prediction as a black-box accuracy race, **Beyond the Waves** separates the workflow into two clean, reproducible stages:

1. **[`notebooks/01_eda_and_preprocessing.ipynb`](notebooks/01_eda_and_preprocessing.ipynb)** — Audits missing values, quantifies socioeconomic and demographic survival disparities, engineers domain-informed indicators, and outputs a clean modeling matrix (`data/titanic_clean.csv`).
2. **[`notebooks/02_survival_modeling.ipynb`](notebooks/02_survival_modeling.ipynb)** — Trains an interpretable Logistic Regression model, evaluates threshold-independent ranking (ROC-AUC), inspects log-odds feature coefficients, and compares unscaled vs. standardized pipelines.

---

## End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Titanic Manifest<br/>(891 rows × 15 cols)"] --> B["Missing Value Imputation<br/>age → median (28.0)<br/>embarked → mode ('S')"]
    B --> C["Feature Engineering<br/>has_deck = notna(deck)"]
    C --> D["One-Hot Encoding<br/>sex_male, embarked_Q/S<br/>(drop_first=True)"]
    D --> E["80 / 20 Split<br/>Train: 712 | Test: 179"]
    E --> F["Logistic Regression<br/>(max_iter=1000)"]
    F --> G["Evaluation & Log-Odds<br/>Acc: 80.45% | AUC: 0.8893"]

    style A fill:#0F2C59,color:#fff,stroke:#365486
    style C fill:#1B9C85,color:#fff,stroke:#0F2C59
    style F fill:#365486,color:#fff,stroke:#0F2C59
    style G fill:#1B9C85,color:#fff,stroke:#0F2C59
```

---

## Dataset Description & Source

* **Source:** `seaborn.load_dataset("titanic")` (derived from the classic 1912 RMS *Titanic* passenger manifest).
* **Size:** **891 passengers**, **15 raw columns**, target `survived` (`0` = Did Not Survive: `61.62%`, `1` = Survived: `38.38%`).
* **Output Clean Dataset:** [`data/titanic_clean.csv`](data/titanic_clean.csv) (`891 rows × 11 numeric/boolean columns`, zero missing values).

<details>
<summary><b>View Missing Value Audit & Selected Feature Schema</b></summary>

| Raw Column | Missing Count | Missing % | Handling Strategy |
| :--- | :---: | :---: | :--- |
| `deck` | 688 | 77.22% | Converted to binary `has_deck` (`1` if recorded, `0` otherwise) |
| `age` | 177 | 19.87% | Imputed with median (`28.0` years) |
| `embarked` | 2 | 0.22% | Imputed with mode (`'S'` — Southampton) |
| `embark_town` | 2 | 0.22% | Dropped (redundant with `embarked`) |
| `alive`, `class`, `who`, `adult_male` | 0 | 0.00% | Dropped to avoid target leakage or duplicate encoding |

</details>

---

## Exploratory Data Analysis

Historical evacuation protocols (*"women and children first"*) and passenger class access to upper decks leave clear statistical signatures in the data:

* **Sex Disparity:** Female passengers survived at a rate nearly **4× higher** than male passengers.
* **Socioeconomic Class:** 1st-class passengers had dramatically higher survival rates than 3rd-class passengers.
* **Age Group:** Children (`< 18` years, with median-imputed ages) survived at **54.0%** (`n = 113`) compared to **36.1%** for adults (`n = 778`).

<div align="center">
  <img src="assets/survival_overview.png" alt="Titanic Exploratory Survival Analysis" width="95%"/>
  <br/><sub><i>Figure 1: Overall survival balance, survival rates by sex and passenger class, and age distributions.</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/correlation_heatmap.png" alt="Titanic Correlation Matrix" width="75%"/>
  <br/><sub><i>Figure 2: Correlation heatmap highlighting inverse survival correlations with <code>pclass</code> (-0.34) and <code>adult_male</code> (-0.56), and positive correlation with <code>fare</code> (+0.26).</i></sub>
</div>

---

## Data Preprocessing & Feature Engineering

All transformations are implemented as modular, deterministic Python functions in [`01_eda_and_preprocessing.ipynb`](notebooks/01_eda_and_preprocessing.ipynb):

* **`clean_titanic_data()`** — Median age imputation (`28.0`), mode port imputation (`S`), and **`has_deck`** binary feature creation (`1` when cabin deck is known).
* **`select_model_features()`** — Keeps `survived`, `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `has_deck`, and `alone`.
* **`encode_categorical_features()`** — Applies `pd.get_dummies(..., drop_first=True)` yielding `sex_male`, `embarked_Q`, and `embarked_S`.

---

## Model Architecture: Logistic Regression

Logistic Regression estimates survival probability by passing a linear combination of passenger attributes through the sigmoid function:

$$P(\text{Survived} = 1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}$$

Each learned coefficient $w_j$ directly represents the change in **log-odds** of survival per unit increase in feature $x_j$, making the model auditable for tabular risk analysis.

---

## Actual Results & Metrics

Evaluated on the held-out **20% test set** (`n = 179`, `105` non-survivors / `74` survivors, `random_state = 42`):

| Model Configuration | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | **0.8045** | **0.7826** | **0.7297** | **0.7552** | **0.8893** |
| **Pipeline (`StandardScaler` + LR)** | 0.8045 | 0.7826 | 0.7297 | 0.7552 | 0.8869 |

<div align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion Matrix" width="46%"/>
  <img src="assets/roc_curve.png" alt="ROC Curve" width="49%"/>
  <br/><sub><i>Figure 3: Test-set Confusion Matrix (<code>[[90, 15], [20, 54]]</code>) and ROC Curve (AUC = 0.8893).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/feature_coefficients.png" alt="Feature Coefficients" width="80%"/>
  <br/><sub><i>Figure 4: Learned log-odds weights — <code>has_deck</code> (+0.608) boosts predicted survival, while <code>sex_male</code> (-2.545), <code>pclass</code> (-0.694), and <code>alone</code> (-0.620) reduce survival odds.</i></sub>
</div>

---

## Installation & Execution

```bash
# 1. Clone the repository
git clone https://github.com/Hadjerkhaw/beyond-the-waves.git
cd beyond-the-waves

# 2. Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Launch Jupyter and execute notebooks in order
jupyter notebook notebooks/
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Sex, passenger class, traveling alone, and recorded cabin status explain most of the survival signal, achieving **80.45% accuracy** and **0.8893 ROC-AUC** with a clean linear decision boundary.
* **Limitations:** Global median age imputation ignores age differences across passenger classes, and Logistic Regression cannot model non-linear interactions (e.g., *child × passenger class*) without explicit interaction terms.
* **Future Improvements:** Engineer passenger title features (`Mr`, `Mrs`, `Miss`, `Master`), compute family-size buckets, and benchmark tree-based ensembles with Stratified K-Fold cross-validation.
