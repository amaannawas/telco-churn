# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). This project predicts whether a telecom customer will churn using the Telco Customer Churn dataset, and compares three classifiers:

- K-Nearest Neighbours
- Logistic Regression
- Random Forest

Each model is evaluated with default hyperparameters (Setting 1, baseline) and again after hyperparameter tuning (Setting 2, tuned). A tuned gradient boosting model is included as an outside benchmark.

## Results

Test-set scores for the churn class (1,409 customers, 26.5% churn, threshold 0.5 unless stated). The primary metric is F1.

| Model | Setting | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|---|
| Majority class (reference) | – | 0.000 | 0.000 | 0.000 | 0.500 |
| KNN | Baseline | 0.544 | 0.524 | 0.565 | 0.783 |
| Logistic Regression | Baseline | 0.592 | 0.551 | 0.640 | 0.840 |
| Random Forest | Baseline | 0.556 | 0.508 | 0.615 | 0.824 |
| KNN | Tuned | 0.590 | 0.797 | 0.469 | 0.815 |
| Logistic Regression | Tuned | 0.618 | 0.781 | 0.511 | 0.840 |
| Random Forest | Tuned | 0.642 | 0.797 | 0.537 | 0.845 |
| Gradient Boosting (benchmark) | Tuned | 0.634 | 0.786 | 0.531 | 0.845 |
| **Logistic Regression (final: reweighed, threshold 0.55)** | **Tuned** | **0.608** | **0.719** | **0.526** | **0.832** |

Random Forest and Logistic Regression are statistically tied over 5-fold cross-validation repeated 10 times (corrected resampled t-test, p = 0.65), so the more interpretable Logistic Regression is the final model. It is trained with reweighing to reduce the bias against senior citizens, and its threshold is chosen with cross-validation. Full results are in `results/` and in the notebook.

## Repository structure

```
telco-churn/
├── data/            Raw dataset and its source
├── notebooks/       Analysis notebook (all code)
├── figures/         Plots used in the report (fig01–fig14)
├── results/         Cross-validation, test, significance and fairness results; best hyperparameters
└── requirements.txt
```

Notebook sections: 1 Setup · 2 Data loading and audit · 3 Exploratory data analysis · 4 Data cleaning · 5 Feature engineering · 6 Train/test split and preprocessing pipelines · 7 Baseline models · 8 Hyperparameter tuning · 9 Model comparison and selection · 10 Decision threshold · 11 Fairness analysis and bias mitigation · 12 Model interpretation · 13 Final evaluation on the test set · 14 Summary.

Sections 7 to 12 use the training set only. The test set is used once, in Section 13.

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

Open `notebooks/churn_analysis.ipynb` and run all cells. A full run takes about 15–20 minutes. It writes the figures to `figures/` and these files to `results/`:

- `cv_results.csv`: 5-fold cross-validation scores (mean and standard deviation) for all models
- `best_params.json`: selected hyperparameters of the tuned models
- `repeated_cv_results.csv`, `significance_tests.csv`: repeated cross-validation scores and corrected resampled t-tests
- `bias_mitigation_cv.csv`: fairness and performance of four bias mitigation options (cross-validation)
- `feature_importance.csv`: Gini and permutation importances
- `test_results.csv`, `bootstrap_ci.csv`: test-set scores and bootstrap confidence intervals
- `fairness_by_group.csv`, `fairness_gaps.csv`: error rates and fairness gaps of the final model by gender and senior-citizen group

All random steps use a fixed seed (42), so results are reproducible. Small differences in the fourth decimal place can occur between machines.

## Dataset

Telco Customer Churn (IBM sample data), available on Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn. See `data/README.md`.
