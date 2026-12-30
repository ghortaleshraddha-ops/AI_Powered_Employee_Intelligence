"""Interactive dashboard: streamlit run app.py"""
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from config import OUT, MODEL
from eda import load_clean
from sql_analysis import run

st.set_page_config(page_title="Employee Intelligence", layout="wide")
st.title("AI-Powered Employee Intelligence System")
st.caption("Educational project with synthetic data. Not for real employment decisions.")
if not MODEL.exists():
    st.error("Run `python train_model.py` first.")
    st.stop()

df = load_clean()
overview, sql, predict, model_tab, chat = st.tabs(
    ["Overview", "SQL", "Prediction", "Model", "HR Assistant"])

with overview:
    a, b = st.columns(2)
    a.metric("Employees", len(df))
    b.metric("Attrition rate", f"{df['Attrition'].eq('Yes').mean():.1%}")
    st.plotly_chart(px.histogram(df, x="Department", color="Attrition", barmode="group"))
    st.plotly_chart(px.box(df, x="Attrition", y="MonthlySalary"))

with sql:
    for name, table in run().items():
        st.subheader(name)
        st.dataframe(table, hide_index=True)

with predict:
    row = {
        "Age": st.slider("Age", 21, 59, 30),
        "Experience": st.slider("Experience (years)", 0, 19, 5),
        "MonthlySalary": st.number_input("Monthly salary", 20000, 120000, 60000, 1000),
        "JobSatisfaction": st.slider("Job satisfaction", 1, 4, 3),
        "WorkLifeBalance": st.slider("Work-life balance", 1, 4, 3),
        "PerformanceRating": st.slider("Performance rating", 1, 4, 3),
        "Department": st.selectbox("Department", sorted(df["Department"].unique())),
        "OverTime": st.selectbox("Overtime", ["No", "Yes"]),
    }
    if st.button("Predict"):
        score = joblib.load(MODEL).predict_proba(pd.DataFrame([row]))[0, 1]
        st.metric("Model attrition score", f"{score:.0%}")
        st.warning("This model misses most leavers. Do not rely on this score.")

with model_tab:
    st.code((OUT / "model_evaluation.txt").read_text())
    importance = pd.read_csv(OUT / "feature_importance.csv")
    st.plotly_chart(px.bar(importance, x="Importance", y="Feature", orientation="h"))

with chat:
    question = st.text_input("Ask about HR policy")
    if question:
        from assistant import ask  # loaded only when needed
        st.write(ask(question))
