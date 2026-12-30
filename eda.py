"""Data cleaning and exploratory analysis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import DATA, OUT, NUMERIC, CATEGORICAL


def load_clean():
    df = pd.read_csv(DATA).drop_duplicates(subset="EmployeeID")
    for col in CATEGORICAL + ["Attrition"]:
        df[col] = df[col].str.strip()
    df = df[df["Attrition"].isin(["Yes", "No"])].copy()
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    df[NUMERIC] = df[NUMERIC].fillna(df[NUMERIC].median())
    return df.dropna(subset=CATEGORICAL)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_clean()
    print(df.describe().round(2))
    print(df["Attrition"].value_counts(normalize=True))
    left = df["Attrition"].eq("Yes")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    df["Attrition"].value_counts().plot.bar(ax=axes[0, 0], title="Attrition count")
    for ax, col in zip(axes.flat[1:3], CATEGORICAL):
        left.groupby(df[col]).mean().plot.bar(ax=ax, title=f"Attrition rate: {col}")
    df.boxplot(column="MonthlySalary", by="Attrition", ax=axes[1, 1])
    fig.suptitle("Employee EDA")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=120)


if __name__ == "__main__":
    main()
