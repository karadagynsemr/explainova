# Explainova

**Explainova** is a no-code explainable machine learning platform designed for researchers who want to analyze tabular datasets without writing code.

The main goal of Explainova is not only to train machine learning models, but also to make the full analysis process visible, understandable, and reportable. The platform guides users from dataset upload to preprocessing, model comparison, explainability analysis, and Word report generation.

---

## Project Motivation

Many researchers collect valuable datasets in fields such as genetics, healthcare, education, and social sciences. However, building machine learning models usually requires coding skills, data preprocessing knowledge, metric interpretation, and explainability techniques.

Explainova aims to make this process easier by providing a guided no-code workflow for tabular machine learning analysis.

---

## Key Features

- Upload tabular datasets in CSV, XLSX, XLS, and TSV formats
- Preview dataset structure, missing values, rows, and columns
- Select target column and features manually or automatically
- Automatic preprocessing with an audit report
- Missing value handling
- Duplicate row removal
- ID-like column detection
- High-cardinality categorical feature handling
- Ordinal and one-hot encoding
- Outlier detection and capping using IQR
- Optional feature reduction using Variance Threshold and Pairwise Correlation
- Automatic classification/regression problem detection
- Multiple model comparison
- Classification metrics: Accuracy, Precision, Recall, F1 Score, ROC AUC
- Regression metrics: R² Score, MAE, RMSE
- Confusion matrix and ROC curve visualization
- SHAP-based explainability
- PDP/ICE feature behavior analysis
- K-Fold stability check
- Word report generation with results, charts, and explanations

---

## Why Explainova?

Explainova focuses on making machine learning accessible and explainable for non-coder researchers.

Instead of hiding the process behind a single automatic button, Explainova shows:

- how the data was cleaned,
- which features were used,
- which models were compared,
- how the metrics should be interpreted,
- which features influenced the model,
- and how the final results can be reported.

The platform is designed to support explainable and defensible machine learning analysis.

---

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- scikit-learn
- XGBoost
- SHAP
- Matplotlib
- python-docx
- openpyxl
- xlrd

---

## Supported Models

### Classification

- Logistic Regression
- SVM
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier

### Regression

- Ridge Regression
- SVR
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

---

## Explainability Methods

Explainova uses SHAP to explain model behavior.

SHAP helps users understand:

- which features are most important,
- whether a feature pushes the prediction up or down,
- how strongly each feature affects the model output.

Explainova also includes PDP/ICE analysis to show how model predictions change when a selected feature changes.

> Note: Explainability outputs describe model behavior, not real-world causality.

## Installation

The development container uses Python 3.11. From a terminal on macOS or Linux, run

```bash
git clone https://github.com/karadagynsemr/explainova.git
cd explainova
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py -3.11 -m venv .venv` and activate with
`.\.venv\Scripts\Activate.ps1` in PowerShell. Open the local URL printed by Streamlit.

## When does zero mean missing?

A retry count of zero can mean that a request succeeded on its first attempt.
A duration of zero might mean that a timer failed. If your data dictionary
confirms this convention, select only the duration column in **Zero value check**.
Explainova keeps the retry count and replaces the missing duration with the
median of the observed durations. For 10, 20, 21, and 30, that median is 20.5.

## Tests and contributions

Run `python -m unittest discover -s tests -v` from the repository root.
The [contribution guide](CONTRIBUTING.md) explains how to reproduce a problem,
test a fix and submit a pull request.

## Developers

Şeyda Nur Sert and Yunus Emre Karadağ

## License

Copyright 2026 Şeyda Nur Sert and Yunus Emre Karadağ.

Explainova's original source code is licensed under the
[Apache License, Version 2.0](LICENSE). The datasets in `data/raw/` are excluded
from this grant. Check the original source and terms for each dataset before
reusing or redistributing it. Third-party dependencies retain their own licenses.
