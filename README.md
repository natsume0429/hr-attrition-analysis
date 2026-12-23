# HR Attrition Risk Analysis

An end-to-end data analysis project: synthetic employee data generation,
exploratory analysis, and a comparison of three attrition prediction models
(logistic regression, random forest, gradient boosting) with hold-out
evaluation, tests, and CI.

> **Data disclaimer:** every row in this project is **simulated**. No real
> employee, employer, or client data is used. The relationships between
> features and attrition are assumptions written into the generator
> (`src/generate_data.py`), so the results below demonstrate the analysis
> workflow — they are **not** findings about any real workforce and must not
> be cited as such.

## Why this project

I work in HR Operations and data analysis. This project connects the two:
it shows how HR data *could* be structured, explored, and modeled to flag
attrition risk, using a transparent synthetic dataset so the whole pipeline
can be shared publicly without touching confidential information.

## Pipeline

```
src/generate_data.py   ->  data/employees.csv      (1,500 synthetic employees)
src/eda.py             ->  outputs/*.png, outputs/eda_summary.md
src/train_model.py     ->  outputs/metrics.json, roc_curves.png,
                           feature_importance.png
notebooks/01_eda.ipynb ->  executed EDA notebook (same helpers as src/eda.py)
tests/                 ->  pytest suite for generation, EDA, and modeling
```

## Data

1,500 synthetic employees across six fictional departments, with features
such as tenure, overtime hours, remote-work days, performance rating,
training hours, years since promotion, commute time, and survey scores
(job satisfaction, work-life balance, engagement). The target `attrition`
(1 = left within the observation year) is drawn from a hand-written logistic
function of overtime, satisfaction, work-life balance, tenure, time since
promotion, commute, engagement, pay relative to the department/level norm,
remote days, plus unobserved individual variation. See `DATA_DICTIONARY` in
`src/generate_data.py` for column definitions.

Observed in the generated sample (seed 42): **302 of 1,500 employees left
(20.1%)**.

## Exploratory findings (synthetic data)

Full tables: [`outputs/eda_summary.md`](outputs/eda_summary.md)

- Attrition rises monotonically with overtime: **7.7%** at 0–10 h/month to
  **35.8%** at 45–80 h/month.
- Attrition falls with job satisfaction: **44.4%** at score 1 vs **11.4%**
  at score 5.
- By department, Sales is highest (**27.7%**) and Finance lowest (**13.6%**),
  largely reflecting the department overtime assumptions in the generator.
- Strongest correlations with attrition: overtime hours (**+0.22**),
  job satisfaction (**−0.19**), work-life balance (**−0.15**),
  engagement (**−0.13**). Salary level alone is near zero (+0.01) because
  the generator keys on pay *relative* to the department/level norm.

![Attrition rate by overtime](outputs/attrition_by_overtime.png)

## Models

Stratified 80/20 split (train 1,200 / test 300, with 60 leavers in test).
Numeric features are standard-scaled, department is one-hot encoded.
`employee_id` and `gender` are excluded from the features. Logistic
regression and random forest use class weighting to handle the imbalance.

Hold-out results (seed 42, threshold 0.5):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.623 | 0.298 | 0.650 | 0.408 | 0.691 | 0.366 |
| Random forest | 0.770 | 0.404 | 0.317 | 0.355 | 0.698 | 0.375 |
| Gradient boosting | 0.787 | 0.389 | 0.117 | 0.180 | 0.657 | 0.348 |

![ROC curves](outputs/roc_curves.png)

Reading these honestly: ranking ability is modest (ROC-AUC ≈ 0.66–0.70),
which is expected — the generator includes substantial unobserved variation,
so attrition is only partly predictable from the observed features. The
class-weighted logistic regression trades precision for recall (it flags
more people, catching 65% of leavers), while gradient boosting at the
default threshold is conservative and misses most leavers despite the
highest accuracy — a reminder that accuracy is the wrong headline metric
for imbalanced HR problems. For a real retention use case, the threshold
would be chosen from intervention capacity and cost, not fixed at 0.5.

![Random forest feature importance](outputs/feature_importance.png)

## Limitations

- **Synthetic data.** Effect sizes, base rates, and department differences
  are assumptions, not measurements. Nothing here estimates real attrition
  drivers or achievable model performance.
- **Single hold-out split.** No cross-validation or hyperparameter search;
  small test set (60 leavers) means metrics have wide uncertainty.
- **No fairness analysis.** `gender` is excluded from features, but a real
  deployment would need bias audits across protected attributes, which this
  demo does not attempt.
- **No causal claims.** Associations in EDA and feature importance do not
  show that changing a feature would change attrition.
- **No deployment.** No model serving, monitoring, or HR workflow
  integration; predictions about individuals would need governance,
  consent, and human review before any real use.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.generate_data   # writes data/employees.csv
python -m src.eda             # writes charts + outputs/eda_summary.md
python -m src.train_model     # writes outputs/metrics.json + charts
python -m pytest -q           # 9 tests
```

Requires Python 3.10+. CI (GitHub Actions) runs the tests and the full
pipeline on Python 3.10 and 3.12.

## Project structure

```
.
├── .github/workflows/ci.yml
├── data/employees.csv          # generated synthetic data (seed 42)
├── notebooks/01_eda.ipynb      # executed EDA notebook
├── outputs/                    # charts, eda_summary.md, metrics.json
├── src/
│   ├── generate_data.py        # synthetic data generator + data dictionary
│   ├── eda.py                  # EDA tables and charts
│   └── train_model.py          # model comparison and evaluation
├── tests/test_pipeline.py
├── requirements.txt
├── requirements-dev.txt
└── LICENSE                     # MIT
```
