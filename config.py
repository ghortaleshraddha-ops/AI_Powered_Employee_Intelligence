from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "employee_dataset.csv"
DB = ROOT / "data" / "employees.db"
OUT = ROOT / "outputs"
MODEL = OUT / "employee_attrition_model.pkl"
HR_DOCS = ROOT / "hr_docs"
NUMERIC = ["Age", "Experience", "MonthlySalary", "JobSatisfaction",
           "WorkLifeBalance", "PerformanceRating"]
CATEGORICAL = ["Department", "OverTime"]
SEED = 42
