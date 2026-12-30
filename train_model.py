"""Train, evaluate and save the Random Forest attrition model."""
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import OUT, MODEL, NUMERIC, CATEGORICAL, SEED
from eda import load_clean


def main():
    OUT.mkdir(exist_ok=True)
    df = load_clean()
    X = df[NUMERIC + CATEGORICAL]
    y = df["Attrition"].eq("Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])),
        ("classifier", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED)),
    ]).fit(X_train, y_train)
    pred = model.predict(X_test)

    results = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1 Score": f1_score(y_test, pred),
    }
    baseline = DummyClassifier().fit(X_train, y_train).score(X_test, y_test)

    joblib.dump(model, MODEL)
    (OUT / "evaluation_results.json").write_text(json.dumps(results, indent=4))
    lines = ["AI-POWERED EMPLOYEE INTELLIGENCE SYSTEM", "-" * 39]
    lines += [f"{k}: {v:.4f}" for k, v in results.items()]
    (OUT / "model_evaluation.txt").write_text("\n".join(lines) + "\n")
    pd.DataFrame({
        "Feature": model[0].get_feature_names_out(),
        "Importance": model[-1].feature_importances_,
    }).sort_values("Importance", ascending=False).to_csv(
        OUT / "feature_importance.csv", index=False)

    print("\n".join(lines))
    print(f"Baseline accuracy (always 'stays'): {baseline:.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))


if __name__ == "__main__":
    main()
