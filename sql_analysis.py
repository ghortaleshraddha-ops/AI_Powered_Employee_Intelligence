"""Load the data into SQLite and run analysis queries."""
import sqlite3
from contextlib import closing
import pandas as pd
from config import DB
from eda import load_clean

RATE = "ROUND(100.0 * AVG(Attrition = 'Yes'), 2) AS attrition_pct"
QUERIES = {
    "By department": f"SELECT Department, COUNT(*) AS employees, {RATE} "
                     "FROM employees GROUP BY Department ORDER BY attrition_pct DESC",
    "By overtime": f"SELECT OverTime, COUNT(*) AS employees, {RATE} "
                   "FROM employees GROUP BY OverTime",
    "By job satisfaction": f"SELECT JobSatisfaction, {RATE} "
                           "FROM employees GROUP BY JobSatisfaction",
    "Average salary": "SELECT Department, ROUND(AVG(MonthlySalary)) AS avg_salary "
                      "FROM employees GROUP BY Department",
}


def run():
    with closing(sqlite3.connect(DB)) as con:
        load_clean().to_sql("employees", con, if_exists="replace", index=False)
        return {name: pd.read_sql_query(q, con) for name, q in QUERIES.items()}


if __name__ == "__main__":
    for name, table in run().items():
        print(f"\n{name}\n{table.to_string(index=False)}")
