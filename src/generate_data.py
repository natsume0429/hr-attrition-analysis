"""Generate a fully synthetic employee dataset for attrition analysis.

IMPORTANT: Every row in the generated data is simulated. No real employee,
employer, or client data is used anywhere in this project. The relationships
between features and attrition are assumptions chosen by the author (see
``DATA_DICTIONARY`` and the README) so that the analysis pipeline can be
demonstrated end to end; they are not findings about any real workforce.

Usage:
    python -m src.generate_data [--n 1500] [--seed 42] [--out data/employees.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEPARTMENTS = [
    "Engineering",
    "Sales",
    "Operations",
    "Customer Support",
    "Finance",
    "Human Resources",
]
DEPARTMENT_WEIGHTS = [0.30, 0.22, 0.18, 0.15, 0.08, 0.07]

# Department-level offsets used only to make the synthetic data less uniform.
DEPT_OVERTIME_MEAN = {
    "Engineering": 28,
    "Sales": 32,
    "Operations": 24,
    "Customer Support": 18,
    "Finance": 22,
    "Human Resources": 14,
}
DEPT_SALARY_BASE = {
    "Engineering": 520_000,
    "Sales": 480_000,
    "Operations": 420_000,
    "Customer Support": 340_000,
    "Finance": 500_000,
    "Human Resources": 430_000,
}

DATA_DICTIONARY = {
    "employee_id": "Synthetic ID (E0001, ...). Not a real person.",
    "age": "Age in years (22-60).",
    "gender": "Synthetic demographic label. Excluded from model features.",
    "department": "One of six fictional departments.",
    "job_level": "Seniority band 1 (junior) to 5 (senior manager).",
    "tenure_years": "Years at the company.",
    "monthly_salary_jpy": "Gross monthly salary in JPY (simulated).",
    "overtime_hours_month": "Average monthly overtime hours.",
    "remote_days_week": "Remote-work days per week (0-5).",
    "performance_rating": "Latest performance rating, 1-5.",
    "training_hours_year": "Training hours in the last year.",
    "years_since_promotion": "Years since last promotion.",
    "commute_minutes": "One-way commute in minutes.",
    "job_satisfaction": "Survey score 1-5 (higher is more satisfied).",
    "work_life_balance": "Survey score 1-5 (higher is better).",
    "engagement_score": "Survey score 0-100 (higher is more engaged).",
    "attrition": "Target: 1 = left within the observation year, 0 = stayed.",
}


def _clip_round(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip(np.round(values), low, high)


def generate_employees(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Return a synthetic employee DataFrame with an ``attrition`` target.

    The attrition probability comes from a hand-written logistic function of
    overtime, satisfaction, work-life balance, tenure, time since promotion,
    commute, engagement, and salary relative to the department/level norm.
    Because these effects are baked in by construction, model performance on
    this data only shows that the pipeline works - it says nothing about
    real-world predictability.
    """
    rng = np.random.default_rng(seed)

    department = rng.choice(DEPARTMENTS, size=n, p=DEPARTMENT_WEIGHTS)
    age = _clip_round(rng.normal(36, 8, n), 22, 60).astype(int)
    gender = rng.choice(["Female", "Male"], size=n, p=[0.48, 0.52])
    job_level = _clip_round((age - 22) / 9 + rng.normal(0, 0.9, n), 1, 5).astype(int)
    tenure_years = np.round(
        np.clip(rng.gamma(shape=2.0, scale=2.2, size=n), 0.1, 25), 1
    )
    tenure_years = np.minimum(tenure_years, age - 21)

    salary_base = np.array([DEPT_SALARY_BASE[d] for d in department], dtype=float)
    monthly_salary = np.round(
        salary_base * (0.72 + 0.16 * job_level) * rng.lognormal(0, 0.12, n) / 1000
    ) * 1000

    overtime_mean = np.array([DEPT_OVERTIME_MEAN[d] for d in department], dtype=float)
    overtime = np.round(np.clip(rng.normal(overtime_mean, 12, n), 0, 80), 1)
    remote_days = rng.choice([0, 1, 2, 3, 4, 5], size=n,
                             p=[0.18, 0.17, 0.25, 0.20, 0.12, 0.08])
    performance = _clip_round(rng.normal(3.4, 0.8, n), 1, 5).astype(int)
    training_hours = np.round(np.clip(rng.gamma(2.0, 14, n), 0, 120), 1)
    years_since_promotion = np.round(
        np.minimum(rng.gamma(1.8, 1.4, n), tenure_years), 1
    )
    commute = np.round(np.clip(rng.normal(45, 22, n), 5, 120), 0)

    # Survey scores drift down with heavy overtime; engagement follows them.
    satisfaction = _clip_round(
        3.6 - 0.018 * overtime + rng.normal(0, 0.85, n), 1, 5
    ).astype(int)
    work_life = _clip_round(
        3.7 - 0.022 * overtime + 0.12 * remote_days + rng.normal(0, 0.85, n), 1, 5
    ).astype(int)
    engagement = np.round(
        np.clip(38 + 7 * satisfaction + 4 * work_life + rng.normal(0, 9, n), 0, 100), 1
    )

    # Salary relative to the department/level norm (1.0 = exactly at norm).
    salary_ratio = monthly_salary / (salary_base * (0.72 + 0.16 * job_level))

    logit = (
        -2.05
        + 0.035 * overtime
        - 0.42 * (satisfaction - 3)
        - 0.30 * (work_life - 3)
        - 0.16 * np.minimum(tenure_years, 8)
        + 0.22 * years_since_promotion
        + 0.008 * commute
        - 0.016 * (engagement - 60)
        - 1.1 * (salary_ratio - 1.0)
        - 0.10 * remote_days
        + rng.normal(0, 0.55, n)  # unobserved individual variation
    )
    probability = 1 / (1 + np.exp(-logit))
    attrition = (rng.random(n) < probability).astype(int)

    return pd.DataFrame(
        {
            "employee_id": [f"E{i + 1:04d}" for i in range(n)],
            "age": age,
            "gender": gender,
            "department": department,
            "job_level": job_level,
            "tenure_years": tenure_years,
            "monthly_salary_jpy": monthly_salary.astype(int),
            "overtime_hours_month": overtime,
            "remote_days_week": remote_days,
            "performance_rating": performance,
            "training_hours_year": training_hours,
            "years_since_promotion": years_since_promotion,
            "commute_minutes": commute.astype(int),
            "job_satisfaction": satisfaction,
            "work_life_balance": work_life,
            "engagement_score": engagement,
            "attrition": attrition,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/employees.csv"))
    args = parser.parse_args()

    df = generate_employees(n=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} synthetic rows to {args.out}")
    print(f"Attrition rate: {df['attrition'].mean():.1%} "
          f"({df['attrition'].sum()} of {len(df)})")


if __name__ == "__main__":
    main()
