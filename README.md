# Predictive Maintenance: Machine Failure Prediction

An end-to-end machine learning project on the AI4I 2020 predictive maintenance dataset: exploratory analysis, baseline models, cross-validation and automated data tests. The focus is on **honest evaluation of a heavily imbalanced problem**, not on chasing a headline score.

## TL;DR

- Failures are rare (3.39%). A model that always answers "no failure" scores **96.6% accuracy with 0% recall**, so accuracy is the wrong metric here.
- A depth-5 decision tree with physics-based features reaches **recall 0.84 ± 0.03 and precision 0.95 ± 0.01** in 5-fold cross-validation. On the held-out test set it catches 56 of 68 failures with 3 false alarms.
- About 14% of failures (modes TWF and RNF) are random by design and cannot be predicted from the sensors. That puts the ceiling for overall recall near 86%, and the model reaches about 84%.
- The data is **synthetic and its failures follow threshold rules**. The scores show that the model rediscovers those rules, not how it would perform on a real machine.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/predictive+maintenance) (UCI Machine Learning Repository): 10,000 records of a simulated milling machine with 14 columns.

| Column | Meaning | Unit |
|---|---|---|
| `type` | Product quality variant (L / M / H) | - |
| `air_temp`, `process_temp` | Air and process temperature | K |
| `rpm` | Rotational speed | rpm |
| `torque` | Torque | Nm |
| `tool_wear` | Cumulative tool wear | min |
| `failure` | **Target**: machine failure | 0/1 |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure modes: tool wear, heat dissipation, power, overstrain, random | 0/1 |

Failure modes follow documented rules: HDF (temperature difference < 8.6 K and speed < 1380 rpm), PWF (power < 3500 W or > 9000 W), OSF (tool wear × torque above a threshold per product type), TWF (tool replaced or failing at a random point between 200 and 240 min of wear) and RNF (purely random).

## Approach

| Notebook | What it does |
|---|---|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Data quality, class imbalance, leakage audit, sensor distributions, physics-based features, validation of the dataset against its documented rules |
| [`02_baseline_models.ipynb`](notebooks/02_baseline_models.ipynb) | Stratified split, dummy baseline, logistic regression and decision tree, recall per failure mode |
| [`03_cross_validation.ipynb`](notebooks/03_cross_validation.ipynb) | 5-fold cross-validation, tree depth selection, out-of-fold recall per failure mode, final test evaluation |

Reusable code lives in [`src/data.py`](src/data.py) (loading, feature engineering, split, preprocessing) and is covered by automated tests.

### Engineered features

`power_w = torque × rpm × 2π/60`, `temp_diff = process_temp − air_temp` and `wear_torque = tool_wear × torque`. They compute only from sensors available before a failure, so they are not leakage. The five failure-mode columns **are** leakage (they encode the target), so they are never model inputs and are used only to evaluate recall per mode.

## Results

### Cross-validation (5 folds, stratified, training set only)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Decision tree (depth 5) · engineered features** | 0.950 ± 0.014 | 0.841 ± 0.032 | 0.892 ± 0.019 |
| Logistic regression (balanced) · engineered features | 0.162 ± 0.008 | 0.841 ± 0.046 | 0.271 ± 0.011 |
| Decision tree (depth 5) · raw sensors | 0.815 ± 0.081 | 0.369 ± 0.089 | 0.499 ± 0.072 |
| Logistic regression · engineered features | 0.774 ± 0.088 | 0.251 ± 0.035 | 0.378 ± 0.048 |
| Logistic regression · raw sensors | 0.761 ± 0.109 | 0.199 ± 0.028 | 0.312 ± 0.026 |

- Engineered features lift the tree's recall from 0.37 to 0.84 and make it much more stable across folds.
- A balanced logistic regression matches the tree's recall but raises roughly five false alarms per real failure (precision 0.16).
- A linear model cannot express two-sided thresholds such as "power below 3500 W or above 9000 W", which is why it barely benefits from the new features.

### Tree depth: underfitting, sweet spot, overfitting

![Train vs validation F1 by tree depth](images/depth_curve.png)

| max_depth | train F1 | validation F1 | validation recall |
|---|---|---|---|
| 2 | 0.599 | 0.594 | 0.424 |
| 3 | 0.714 | 0.699 | 0.542 |
| 4 | 0.719 | 0.705 | 0.550 |
| **5** | 0.900 | **0.892** | **0.841** |
| 6 | 0.907 | 0.881 | 0.804 |
| 8 | 0.934 | 0.880 | 0.827 |
| 10 | 0.956 | 0.856 | 0.819 |
| None | 1.000 | 0.834 | 0.830 |

### Recall per failure mode (out-of-fold predictions on the training set)

| Mode | Cases | Recall |
|---|---|---|
| HDF | 86 | 1.00 |
| PWF | 82 | 1.00 |
| OSF | 82 | 0.98 |
| TWF | 36 | 0.03 |
| RNF | 1 | not evaluable |

The model finds nearly every failure that follows a deterministic rule. TWF is the exception: the tool fails or is replaced at a random point in a 200-240 min window, and nothing in the sensors tells the two cases apart. For that mode the practical answer is a maintenance policy (replace tools before 200 min), not a model.

### Final evaluation on the held-out test set (2,000 rows, 68 failures)

| | Precision | Recall | F1 |
|---|---|---|---|
| Failure class | 0.949 | 0.824 | 0.882 |

Overall accuracy is 0.993, but it is dominated by the healthy majority. With only 68 test failures the recall estimate is wide (roughly 0.73 to 0.91), which is why model selection relies on cross-validation.

![Confusion matrix of the final model](images/final_confusion.png)

## What the EDA found

- No missing values or duplicates; no cleaning needed.
- Correlations with the target are weak (torque 0.19, tool wear 0.11), but failure rate by power decile is strongly non-linear: roughly 17% in the top decile against 0.5-1.2% in the middle.

![Failure rate by power decile](images/failure_by_power.png)

- The HDF, PWF and OSF rules, recomputed from the sensors, reproduce the dataset flags with **0 mismatches** (115, 95 and 98 rows).
- Differences from the dataset description on the UCI page (checked December 2026): 18 of the 19 rows with `RNF = 1` have `failure = 0`, although any mode is supposed to set the label; product-type shares are 60/30/10 instead of 50/30/20; and the count of random failures is 19 instead of 5.

## Testing

11 automated tests (`pytest`) cover:

- **Data contract:** row count, no nulls or duplicates, binary flags, failure count, the documented HDF/PWF/OSF rules against the flags, and the known RNF inconsistency.
- **ML hygiene:** no leakage columns among the model features, and a stratified train/test split with no shared rows.

## Reproduce

Python 3.11+ (developed on 3.14).

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data      # saves the dataset to data/ai4i2020.csv
python -m pytest -v
jupyter lab                      # then open the notebooks in order
```

## Repository structure

```
├── notebooks/        # 01 EDA · 02 baselines · 03 cross-validation
├── src/data.py       # loading, features, split, preprocessing
├── src/download_data.py
├── tests/            # data contract and ML hygiene tests
├── docs/glossary.md  # study glossary (Spanish)
├── images/           # figures used in this README
└── requirements.txt
```

## Limitations and next steps

- Synthetic, rule-based data: scores do not transfer to real machines.
- The decision threshold is the default 0.5, and there is no cost model for false alarms against missed failures.
- Next: tune the threshold with explicit costs, add continuous integration with GitHub Actions, and try the same pipeline on a real run-to-failure dataset.

## References

- Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications.* International Conference on Artificial Intelligence for Industries.
- [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/predictive+maintenance), UCI Machine Learning Repository.
- Müller, A. and Guido, S. *Introduction to Machine Learning with Python*, O'Reilly.

Author: Jorge López Hidalgo
