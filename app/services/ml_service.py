import pickle
import json
import os
import numpy as np
from typing import Dict, List, Tuple, Any

# ─── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml_artifacts")

# ─── Feature config ────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "gender_enc", "age", "hypertension", "heart_disease",
    "smoking_enc", "bmi", "HbA1c_level", "blood_glucose_level",
]

DISPLAY_NAMES = {
    "gender_enc": "Gender",
    "age": "Age",
    "hypertension": "Hypertension",
    "heart_disease": "Heart Disease",
    "smoking_enc": "Smoking History",
    "bmi": "BMI",
    "HbA1c_level": "HbA1c Level",
    "blood_glucose_level": "Blood Glucose Level",
}

# ─── Lazy-loaded artifacts ─────────────────────────────────────────────────────
_artifacts: Dict[str, Any] = {}


def _load_artifacts():
    global _artifacts
    if _artifacts:
        return _artifacts
    _artifacts = {
        "logistic_regression": pickle.load(open(os.path.join(ARTIFACTS_DIR, "logistic_regression.pkl"), "rb")),
        "random_forest": pickle.load(open(os.path.join(ARTIFACTS_DIR, "random_forest.pkl"), "rb")),
        "scaler": pickle.load(open(os.path.join(ARTIFACTS_DIR, "scaler.pkl"), "rb")),
        "le_gender": pickle.load(open(os.path.join(ARTIFACTS_DIR, "le_gender.pkl"), "rb")),
        "le_smoking": pickle.load(open(os.path.join(ARTIFACTS_DIR, "le_smoking.pkl"), "rb")),
        "model_results": json.load(open(os.path.join(ARTIFACTS_DIR, "model_results.json"))),
        "feature_importances": json.load(open(os.path.join(ARTIFACTS_DIR, "feature_importances.json"))),
    }
    # Try loading XGBoost if available
    xgb_path = os.path.join(ARTIFACTS_DIR, "xgboost.pkl")
    if os.path.exists(xgb_path):
        _artifacts["xgboost"] = pickle.load(open(xgb_path, "rb"))
    return _artifacts


def _encode_input(data: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (raw_features, scaled_features)"""
    arts = _load_artifacts()
    gender_enc = arts["le_gender"].transform([data["gender"]])[0]
    smoking_enc = arts["le_smoking"].transform([data["smoking_history"]])[0]

    raw = np.array([[
        gender_enc,
        data["age"],
        int(data["hypertension"]),
        int(data["heart_disease"]),
        smoking_enc,
        data["bmi"],
        data["hba1c_level"],
        data["blood_glucose_level"],
    ]], dtype=float)

    scaled = arts["scaler"].transform(raw)
    return raw, scaled


def _get_model(model_name: str):
    arts = _load_artifacts()
    if model_name not in arts:
        raise ValueError(f"Model '{model_name}' is not available. Choose from: logistic_regression, random_forest, xgboost")
    return arts[model_name]


def predict(data: dict, model_name: str = "random_forest") -> Dict:
    arts = _load_artifacts()
    model = _get_model(model_name)
    raw, scaled = _encode_input(data)

    X = scaled if model_name == "logistic_regression" else raw

    prob = float(model.predict_proba(X)[0][1])
    prediction = prob >= 0.5

    # SHAP-like approximation using feature importances (tree models)
    # For LR use coefficients, for tree models use feature_importances
    shap_vals = _approximate_shap(model, model_name, raw, scaled, prob)
    top_factors = _top_factors(shap_vals, raw[0])

    return {
        "diabetes_risk": prediction,
        "risk_probability": round(prob, 4),
        "risk_percentage": round(prob * 100, 2),
        "risk_category": _risk_category(prob),
        "model_used": model_name,
        "shap_values": shap_vals,
        "top_factors": top_factors,
        "recommendations": _recommendations(prediction, prob, data),
    }


def _approximate_shap(model, model_name: str, raw: np.ndarray, scaled: np.ndarray, prob: float) -> Dict[str, float]:
    """
    Approximates SHAP values using model internals.
    For Random Forest / tree models: feature importance * (feature value - mean) direction.
    For Logistic Regression: coefficient * scaled_feature_value.
    Install the `shap` package for exact SHAP values.
    """
    # Baseline (mean prediction) approximation = 0.5 logit space
    arts = _load_artifacts()
    result = {}

    if model_name == "logistic_regression":
        coefs = model.coef_[0]
        for i, fname in enumerate(FEATURE_NAMES):
            result[fname] = round(float(coefs[i] * scaled[0][i]) * 0.1, 6)
    else:
        fi = np.array(list(arts["feature_importances"].values()))
        # Direction: sign based on whether high value increases risk
        # Use a simple perturbation sign heuristic
        for i, fname in enumerate(FEATURE_NAMES):
            # Rough: positive shap if feature is above median reference
            MEDIANS = [1, 45, 0, 0, 2, 27.3, 5.8, 138]  # from dataset
            direction = 1 if raw[0][i] > MEDIANS[i] else -1
            result[fname] = round(float(fi[i] * direction * (prob - 0.5)), 6)

    return result


def _top_factors(shap_vals: Dict[str, float], raw_row: np.ndarray) -> List[Dict]:
    arts = _load_artifacts()
    sorted_factors = sorted(shap_vals.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
    result = []
    for feat, sv in sorted_factors:
        idx = FEATURE_NAMES.index(feat)
        result.append({
            "feature": feat,
            "display_name": DISPLAY_NAMES[feat],
            "value": round(float(raw_row[idx]), 3),
            "shap_value": round(sv, 6),
            "impact": "increases" if sv > 0 else "decreases",
        })
    return result


def _risk_category(prob: float) -> str:
    if prob < 0.3:
        return "Low"
    elif prob < 0.6:
        return "Moderate"
    else:
        return "High"


def _recommendations(prediction: bool, prob: float, data: dict) -> List[str]:
    recs = []
    if prediction:
        recs.append("⚠️ High diabetes risk detected. Please consult an endocrinologist promptly.")
    else:
        recs.append("✅ Current risk is low. Maintain a healthy lifestyle to keep it that way.")

    if data.get("bmi", 0) >= 25:
        recs.append("🏃 BMI is elevated. A weight reduction of 5–10% through diet and exercise can significantly reduce diabetes risk.")
    if data.get("hba1c_level", 0) >= 5.7:
        recs.append("🩸 HbA1c level indicates pre-diabetic range (≥5.7%). Consider dietary changes and increase physical activity.")
    if data.get("blood_glucose_level", 0) >= 126:
        recs.append("💉 Fasting blood glucose ≥126 mg/dL meets clinical criteria for diabetes diagnosis. Confirm with a second test.")
    elif data.get("blood_glucose_level", 0) >= 100:
        recs.append("📊 Blood glucose is in the pre-diabetic range (100–125 mg/dL). Monitor regularly and limit refined carbohydrates.")
    if data.get("hypertension"):
        recs.append("❤️ Hypertension increases cardiovascular complications. Monitor blood pressure and follow prescribed treatment.")
    if data.get("smoking_history") in ["current", "ever", "former"]:
        recs.append("🚭 Smoking history is a risk factor. Smoking cessation programs are strongly recommended.")

    recs.append("🥗 Follow a balanced diet: emphasize whole grains, vegetables, lean proteins, and limit sugar intake.")
    recs.append("🏥 Schedule regular check-ups with your healthcare provider including HbA1c and fasting glucose tests.")
    return recs


def get_model_comparison() -> Dict:
    arts = _load_artifacts()
    results = arts["model_results"]
    fi = arts["feature_importances"]

    best = max(results.items(), key=lambda x: x[1]["roc_auc"])[0]
    return {
        "models": [
            {"model_name": k, **v} for k, v in results.items()
        ],
        "best_model": best,
        "feature_importances": fi,
        "dataset_info": {
            "total_samples": 100000,
            "diabetic_cases": 8500,
            "non_diabetic_cases": 91500,
            "features": len(FEATURE_NAMES),
            "train_split": "80%",
            "test_split": "20%",
        },
    }


def get_exact_shap(data: dict, model_name: str = "random_forest") -> Dict:
    """
    Uses the `shap` library for exact SHAP values if installed,
    falls back to approximation otherwise.
    """
    arts = _load_artifacts()
    model = _get_model(model_name)
    raw, scaled = _encode_input(data)
    X = scaled if model_name == "logistic_regression" else raw

    prob = float(model.predict_proba(X)[0][1])
    prediction = prob >= 0.5

    try:
        import shap
        if model_name == "logistic_regression":
            explainer = shap.LinearExplainer(model, arts["scaler"].transform(
                np.zeros((1, len(FEATURE_NAMES)))
            ))
            shap_values = explainer.shap_values(X)[0]
            base_val = float(explainer.expected_value)
        else:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X)
            # For binary classification, take class 1 values
            shap_values = sv[1][0] if isinstance(sv, list) else sv[0]
            base_val = float(explainer.expected_value[1]) if hasattr(explainer.expected_value, "__len__") else float(explainer.expected_value)

        shap_dict = {FEATURE_NAMES[i]: round(float(shap_values[i]), 6) for i in range(len(FEATURE_NAMES))}
        method = "exact_shap"
    except ImportError:
        shap_dict = _approximate_shap(model, model_name, raw, scaled, prob)
        base_val = 0.5
        method = "approximated (install `shap` for exact values)"

    return {
        "prediction": prediction,
        "probability": round(prob, 4),
        "base_value": round(base_val, 4),
        "shap_values": shap_dict,
        "feature_values": {FEATURE_NAMES[i]: round(float(raw[0][i]), 3) for i in range(len(FEATURE_NAMES))},
        "method": method,
        "summary": _shap_summary(shap_dict, prediction, prob),
    }


def _shap_summary(shap_dict: Dict, prediction: bool, prob: float) -> str:
    top = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    factors = ", ".join([f"{DISPLAY_NAMES[k]} ({'+' if v > 0 else ''}{v:.4f})" for k, v in top])
    outcome = "high risk" if prediction else "low risk"
    return (
        f"The model predicts {outcome} ({prob*100:.1f}% probability). "
        f"The top contributing features are: {factors}."
    )
