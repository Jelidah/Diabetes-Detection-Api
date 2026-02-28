"""
Run this script after installing xgboost:
    pip install xgboost

It trains an XGBoost model, evaluates it, and saves the artifact
so it becomes available in /compare-models and /predict endpoints.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle
import json
import os

try:
    from xgboost import XGBClassifier
except ImportError:
    print("❌ XGBoost is not installed. Run: pip install xgboost")
    exit(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml_artifacts")
DATA_PATH = os.path.join(BASE_DIR, "diabetes_prediction_dataset.csv")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

le_gender = pickle.load(open(os.path.join(ARTIFACTS_DIR, "le_gender.pkl"), "rb"))
le_smoking = pickle.load(open(os.path.join(ARTIFACTS_DIR, "le_smoking.pkl"), "rb"))

df["gender_enc"] = le_gender.transform(df["gender"])
df["smoking_enc"] = le_smoking.transform(df["smoking_history"])

features = ["gender_enc", "age", "hypertension", "heart_disease", "smoking_enc", "bmi", "HbA1c_level", "blood_glucose_level"]
X = df[features]
y = df["diabetes"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training XGBoost...")
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
}
print(f"XGBoost metrics: {metrics}")

# Save model
pickle.dump(model, open(os.path.join(ARTIFACTS_DIR, "xgboost.pkl"), "wb"))

# Update model_results.json
results_path = os.path.join(ARTIFACTS_DIR, "model_results.json")
results = json.load(open(results_path))
results["xgboost"] = metrics
json.dump(results, open(results_path, "w"), indent=2)

print("✅ XGBoost model saved to ml_artifacts/xgboost.pkl")
print("✅ model_results.json updated with XGBoost metrics")
