# Salary Predictor

[![CI](https://github.com/Vanshgupta72/02-salary-predicter/actions/workflows/ci.yml/badge.svg)](https://github.com/Vanshgupta72/02-salary-predicter/actions/workflows/ci.yml)

A small, reproducible machine-learning project that predicts a salary estimate from years of experience using **Linear Regression** and a Streamlit interface.

## Workflow architecture

```mermaid
flowchart TD
    A[Salary dataset CSV] --> B[src/data.py: load and validate]
    B --> C[train.py: reproducible holdout split]
    C --> D[src/modeling.py: Linear Regression]
    D --> E[Model artifact and training metrics]
    E --> F[app.py: Streamlit interface]
    F --> G[Experience input validation]
    G --> H[Salary estimate in dataset units]
    I[Unit tests] --> B
    I --> D
    I --> F
```

The application uses one input feature (`YearsExperience`) and predicts the dataset's `Salary` target. The diagram describes the repository's local training and inference workflow; it does not imply a hosted API or production deployment.

## Project structure

```text
02_SALARY_PREDICTER/
├── app.py
├── train.py
├── data/
│   └── Salary_dataset.csv
├── models/
│   ├── salary_model.pkl
│   └── training_metrics.json
├── src/
│   ├── config.py
│   ├── data.py
│   └── modeling.py
├── tests/
├── legacy/
└── requirements.txt
```

## Setup

Python 3.9+ is recommended.

```bash
python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model

From the project root:

```bash
python train.py
```

This creates/updates `models/salary_model.pkl` and `models/training_metrics.json` using a reproducible 80/20 holdout split.

## Run the web app

```bash
streamlit run app.py
```

Enter years of experience and click **Predict salary**. The app warns when the input is outside the experience range observed in the training data.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Model and dataset notes

- Model: `sklearn.linear_model.LinearRegression`.
- Input feature: `YearsExperience`.
- Target: `Salary`.
- The supplied dataset has 30 rows. It does not specify a currency in its column names or metadata, so the app deliberately displays dataset units rather than assuming INR or USD.
- Predictions outside the observed training range are extrapolations and may be unreliable.
- This is an educational baseline, not a compensation benchmark or a guarantee of an individual's salary.
- Verify the dataset's source and redistribution licence before publishing it publicly on GitHub.
- Only load pickle/joblib model files from trusted sources; deserializing untrusted files can execute code.

## Original files

The original `MAIN.PY` and `app.py` are preserved under `legacy/` for reference. The maintained entry points are `train.py` and `app.py`.
