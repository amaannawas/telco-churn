# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). This project predicts whether a telecom customer will churn using the Telco Customer Churn dataset, and compares three classifiers:

- K-Nearest Neighbours
- Logistic Regression
- Random Forest

Each model is evaluated with default hyperparameters and again after hyperparameter tuning.

## Repository structure

```
telco-churn/
├── data/            Raw dataset and its source
├── notebooks/       Analysis notebook (EDA, preprocessing, modelling, evaluation)
├── src/             Helper modules
├── figures/         Plots used in the report
├── results/         Metrics and best hyperparameters
└── requirements.txt
```

## Setup

Requires Python 3.14.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

## Dataset

Telco Customer Churn (IBM sample data), available on Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn. See `data/README.md`.
