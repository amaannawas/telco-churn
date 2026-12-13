# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). This project predicts whether a telecom customer will churn using the Telco Customer Churn dataset, and compares three classifiers:

- K-Nearest Neighbours
- Logistic Regression
- Random Forest

Each model is evaluated with default hyperparameters (Setting 1, baseline) and again after hyperparameter tuning (Setting 2, tuned).

## Results

Test-set scores for the churn class (1,409 customers, 26.5% churn, threshold 0.5). The primary metric is F1.

| Model | Setting | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|---|
| Majority class (reference) | – | 0.000 | 0.000 | 0.000 | 0.500 |
| KNN | Baseline | 0.540 | 0.529 | 0.550 | 0.781 |
| Logistic Regression | Baseline | 0.603 | 0.556 | 0.658 | 0.842 |
| Random Forest | Baseline | 0.552 | 0.503 | 0.612 | 0.826 |
| KNN | Tuned | 0.601 | 0.802 | 0.481 | 0.825 |
| Logistic Regression | Tuned | 0.617 | 0.778 | 0.511 | 0.839 |
| **Random Forest** | **Tuned** | **0.632** | **0.770** | **0.535** | **0.843** |

The tuned Random Forest is the final model. Full results, including cross-validation scores and the fairness check, are in `results/` and in the notebook.

## Repository structure

```
telco-churn/
├── data/            Raw dataset and its source
├── notebooks/       Analysis notebook (all code)
├── figures/         Plots used in the report (fig01–fig10)
├── results/         Cross-validation, test and fairness results; best hyperparameters
└── requirements.txt
```

Notebook sections: 1 Setup · 2 Data loading and audit · 3 Exploratory data analysis · 4 Data cleaning · 5 Feature engineering · 6 Train/test split and preprocessing pipelines · 7 Baseline models · 8 Hyperparameter tuning · 9 Evaluation and comparison · 10 Fairness and ethics checks · 11 Summary.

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

## Running

Open `notebooks/churn_analysis.ipynb` and run all cells. A full run takes about 5 minutes. It writes the figures to `figures/` and these files to `results/`:

- `cv_results.csv`: 5-fold cross-validation scores (mean and standard deviation) for all models
- `best_params.json`: selected hyperparameters of the tuned models
- `test_results.csv`: test-set scores for all models
- `fairness_by_group.csv`: error rates of the final model by gender and senior-citizen group

All random steps use a fixed seed (42), so results are reproducible. Small differences in the fourth decimal place can occur between machines.

## Dataset

Telco Customer Churn (IBM sample data), available on Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn. See `data/README.md`.
