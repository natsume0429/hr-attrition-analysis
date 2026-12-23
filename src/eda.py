"""Exploratory analysis of the synthetic attrition dataset.

Reads ``data/employees.csv`` (created by ``src.generate_data``), writes charts
to ``outputs/`` and a short markdown summary to ``outputs/eda_summary.md``.

All data is synthetic; the patterns below reflect the assumptions built into
the generator, not observations of a real workforce.

Usage:
    python -m src.eda [--data data/employees.csv] [--out-dir outputs]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NUMERIC_FEATURES = [
    "age",
    "job_level",
    "tenure_years",
    "monthly_salary_jpy",
    "overtime_hours_month",
    "remote_days_week",
    "performance_rating",
    "training_hours_year",
    "years_since_promotion",
    "commute_minutes",
    "job_satisfaction",
    "work_life_balance",
    "engagement_score",
]


def attrition_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Headcount and attrition rate grouped by a categorical column."""
    grouped = df.groupby(column)["attrition"].agg(["count", "sum", "mean"])
    grouped.columns = ["employees", "leavers", "attrition_rate"]
    grouped[["employees", "leavers"]] = grouped[["employees", "leavers"]].astype(int)
    return grouped.sort_values("attrition_rate", ascending=False)


def binned_rate(df: pd.DataFrame, column: str, bins: list) -> pd.DataFrame:
    """Attrition rate within numeric bins of ``column``."""
    labels = [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]
    bucket = pd.cut(df[column], bins=bins, labels=labels, include_lowest=True)
    grouped = df.groupby(bucket, observed=True)["attrition"].agg(
        ["count", "sum", "mean"]
    )
    grouped.columns = ["employees", "leavers", "attrition_rate"]
    grouped[["employees", "leavers"]] = grouped[["employees", "leavers"]].astype(int)
    return grouped


def correlations(df: pd.DataFrame) -> pd.Series:
    """Point-biserial correlation of each numeric feature with attrition."""
    return (
        df[NUMERIC_FEATURES + ["attrition"]]
        .corr()["attrition"]
        .drop("attrition")
        .sort_values(key=abs, ascending=False)
    )


def _bar_chart(series: pd.Series, title: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = series * 100
    bars = ax.bar(values.index.astype(str), values.values, color="#3b6ea5")
    ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Attrition rate (%)")
    ax.set_ylim(0, max(values.max() * 1.2, 5))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def _md_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame as a markdown table (no extra deps)."""
    cols = [str(frame.index.name or "")] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for idx, row in frame.iterrows():
        cells = [str(idx)] + [
            str(int(v)) if float(v).is_integer() else str(v) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

def run_eda(df: pd.DataFrame, out_dir: Path) -> dict:
    """Write charts + summary; return the key tables for reuse/testing."""
    out_dir.mkdir(parents=True, exist_ok=True)

    by_department = attrition_rate_by(df, "department")
    by_satisfaction = attrition_rate_by(df, "job_satisfaction").sort_index()
    overtime_bins = binned_rate(
        df, "overtime_hours_month", [0, 10, 20, 30, 45, 80]
    )
    tenure_bins = binned_rate(df, "tenure_years", [0, 1, 3, 5, 10, 25])
    corr = correlations(df)

    _bar_chart(by_department["attrition_rate"],
               "Attrition rate by department (synthetic data)",
               "Department", out_dir / "attrition_by_department.png")
    _bar_chart(overtime_bins["attrition_rate"],
               "Attrition rate by monthly overtime hours (synthetic data)",
               "Overtime hours / month", out_dir / "attrition_by_overtime.png")
    _bar_chart(by_satisfaction["attrition_rate"],
               "Attrition rate by job satisfaction score (synthetic data)",
               "Job satisfaction (1-5)", out_dir / "attrition_by_satisfaction.png")
    _bar_chart(tenure_bins["attrition_rate"],
               "Attrition rate by tenure (synthetic data)",
               "Tenure (years)", out_dir / "attrition_by_tenure.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#c0392b" if v > 0 else "#3b6ea5" for v in corr.values]
    ax.barh(corr.index[::-1], corr.values[::-1], color=colors[::-1])
    ax.set_title("Correlation with attrition (synthetic data)")
    ax.set_xlabel("Pearson correlation")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_with_attrition.png", dpi=150)
    plt.close(fig)

    overall = df["attrition"].mean()
    lines = [
        "# EDA summary (synthetic data)",
        "",
        f"- Employees: {len(df)}",
        f"- Leavers: {int(df['attrition'].sum())} "
        f"(attrition rate {overall:.1%})",
        "",
        "## Attrition rate by department",
        "",
        _md_table(by_department.assign(
            attrition_rate=lambda d: (d["attrition_rate"] * 100).round(1)
        )),
        "",
        "## Attrition rate by monthly overtime hours",
        "",
        _md_table(overtime_bins.assign(
            attrition_rate=lambda d: (d["attrition_rate"] * 100).round(1)
        )),
        "",
        "## Attrition rate by job satisfaction (1-5)",
        "",
        _md_table(by_satisfaction.assign(
            attrition_rate=lambda d: (d["attrition_rate"] * 100).round(1)
        )),
        "",
        "## Attrition rate by tenure (years)",
        "",
        _md_table(tenure_bins.assign(
            attrition_rate=lambda d: (d["attrition_rate"] * 100).round(1)
        )),
        "",
        "## Correlation with attrition",
        "",
        _md_table(corr.round(3).to_frame("correlation")),
        "",
        "Note: all data is simulated. These patterns reflect the generator's",
        "assumptions and must not be read as evidence about real employees.",
        "",
    ]
    (out_dir / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "overall_rate": float(overall),
        "by_department": by_department,
        "overtime_bins": overtime_bins,
        "by_satisfaction": by_satisfaction,
        "tenure_bins": tenure_bins,
        "correlations": corr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/employees.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    result = run_eda(df, args.out_dir)
    print(f"Employees: {len(df)}, attrition rate: {result['overall_rate']:.1%}")
    print(f"Charts and summary written to {args.out_dir}/")


if __name__ == "__main__":
    main()
