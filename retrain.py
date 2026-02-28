"""
Run this once to generate all ML artifacts locally.
Usage:
    python retrain.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle, json, os

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml_artifacts")
DATA_PATH     = os.path.join(BASE_DIR, "diabetes_prediction_dataset.csv")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"   {len(df):,} rows loaded")

# ── Encode categoricals ───────────────────────────────────────────────────────
le_gender  = LabelEncoder()
le_smoking = LabelEncoder()
df["gender_enc"]  = le_gender.fit_transform(df["gender"])
df["smoking_enc"] = le_smoking.fit_transform(df["smoking_history"])

features = ["gender_enc", "age", "hypertension", "heart_disease",
            "smoking_enc", "bmi", "HbA1c_level", "blood_glucose_level"]
X = df[features]
y = df["diabetes"]

# ── Split ─────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Scale (for logistic regression) ──────────────────────────────────────────
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

results = {}

# ── Logistic Regression ───────────────────────────────────────────────────────
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
y_pred = lr.predict(X_test_sc)
y_prob = lr.predict_proba(X_test_sc)[:, 1]
results["logistic_regression"] = {
    "accuracy":  round(accuracy_score(y_test, y_pred),  4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall":    round(recall_score(y_test, y_pred),    4),
    "f1":        round(f1_score(y_test, y_pred),        4),
    "roc_auc":   round(roc_auc_score(y_test, y_prob),   4),
}
print(f"{results['logistic_regression']}")

# ── Random Forest ─────────────────────────────────────────────────────────────
print("\n Training Random Forest (this takes ~1 min)...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
results["random_forest"] = {
    "accuracy":  round(accuracy_score(y_test, y_pred),  4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall":    round(recall_score(y_test, y_pred),    4),
    "f1":        round(f1_score(y_test, y_pred),        4),
    "roc_auc":   round(roc_auc_score(y_test, y_prob),   4),
}
print(f" {results['random_forest']}")

fi = dict(zip(features, rf.feature_importances_.tolist()))

# ── Save all artifacts ────────────────────────────────────────────────────────
print("\n Saving artifacts...")
pickle.dump(lr,        open(os.path.join(ARTIFACTS_DIR, "logistic_regression.pkl"), "wb"))
pickle.dump(rf,        open(os.path.join(ARTIFACTS_DIR, "random_forest.pkl"),       "wb"))
pickle.dump(scaler,    open(os.path.join(ARTIFACTS_DIR, "scaler.pkl"),              "wb"))
pickle.dump(le_gender, open(os.path.join(ARTIFACTS_DIR, "le_gender.pkl"),           "wb"))
pickle.dump(le_smoking,open(os.path.join(ARTIFACTS_DIR, "le_smoking.pkl"),          "wb"))
json.dump(results, open(os.path.join(ARTIFACTS_DIR, "model_results.json"), "w"), indent=2)
json.dump(fi,      open(os.path.join(ARTIFACTS_DIR, "feature_importances.json"), "w"), indent=2)

print("\n All artifacts saved to ml_artifacts/")
print("\n Final results:")
for model, metrics in results.items():
    print(f"   {model}: accuracy={metrics['accuracy']} | roc_auc={metrics['roc_auc']}")

print("\nYou can now start the API: uvicorn app.main:app --reload --port 8000")