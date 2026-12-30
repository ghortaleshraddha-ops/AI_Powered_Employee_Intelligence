"""Create synthetic data. Never overwrites an existing dataset."""
import numpy as np
import pandas as pd
from config import DATA, SEED


def create(n=1000):
    rng = np.random.default_rng(SEED)
    return pd.DataFrame({
        "EmployeeID": np.arange(1001, 1001 + n),
        "Age": rng.integers(21, 60, n),
        "Department": rng.choice(["HR", "IT", "Sales", "Finance", "Marketing"], n),
        "Experience": rng.integers(0, 20, n),
        "MonthlySalary": rng.integers(20000, 120000, n),
        "JobSatisfaction": rng.integers(1, 5, n),
        "WorkLifeBalance": rng.integers(1, 5, n),
        "OverTime": rng.choice(["Yes", "No"], n),
        "PerformanceRating": rng.integers(1, 5, n),
        "Attrition": rng.choice(["Yes", "No"], n, p=[0.27, 0.73]),
    })


if __name__ == "__main__":
    if DATA.exists():
        print(f"{DATA} already exists; keeping it.")
    else:
        DATA.parent.mkdir(exist_ok=True)
        create().to_csv(DATA, index=False)
        print(f"Created {DATA}")
