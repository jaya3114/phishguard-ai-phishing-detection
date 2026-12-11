"""
PhishGuard - URL Prediction Service

Loads the trained Random Forest and XGBoost models and runs
real-time phishing classification on URLs using the 21 lexical features
from src.feature_extraction.
"""

from pathlib import Path
import joblib
import pandas as pd

from src.feature_extraction import extract_url_features


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RF_PATH = MODEL_DIR / "random_forest.joblib"
XGB_PATH = MODEL_DIR / "xgboost.joblib"
COMPARISON_PATH = BASE_DIR / "data" / "processed" / "model_comparison.csv"

_MODELS_CACHE = {}


def load_models():
    """Load and cache trained Random Forest and XGBoost models."""
    if "rf" not in _MODELS_CACHE:
        if not RF_PATH.exists():
            raise FileNotFoundError(f"Random Forest model not found: {RF_PATH}")
        _MODELS_CACHE["rf"] = joblib.load(RF_PATH)

    if "xgb" not in _MODELS_CACHE:
        if not XGB_PATH.exists():
            raise FileNotFoundError(f"XGBoost model not found: {XGB_PATH}")
        _MODELS_CACHE["xgb"] = joblib.load(XGB_PATH)

    return _MODELS_CACHE["rf"], _MODELS_CACHE["xgb"]


def _single_model_result(model, feature_df, model_name):
    """Run inference for one classifier (0 = Phishing, 1 = Legitimate)."""
    classes = list(model.classes_)
    phishing_idx = classes.index(0)
    legit_idx = classes.index(1)

    probs = model.predict_proba(feature_df)[0]
    phishing_prob = float(probs[phishing_idx])
    legit_prob = float(probs[legit_idx])
    pred_label = int(model.predict(feature_df)[0])

    return {
        "model": model_name,
        "prediction": "Phishing" if pred_label == 0 else "Legitimate",
        "label": pred_label,
        "phishing_probability": round(phishing_prob * 100, 2),
        "legitimate_probability": round(legit_prob * 100, 2),
    }


def predict_url(url, model_choice="ensemble"):
    """Extract features from a URL and classify it using trained models."""
    features = extract_url_features(url)
    rf_model, xgb_model = load_models()

    feature_order = list(rf_model.feature_names_in_)
    feature_df = pd.DataFrame([[features[name] for name in feature_order]], columns=feature_order)

    rf_result = _single_model_result(rf_model, feature_df, "Random Forest")
    xgb_result = _single_model_result(xgb_model, feature_df, "XGBoost")

    if model_choice == "random_forest":
        phishing_pct = rf_result["phishing_probability"]
        active_model = "Random Forest"
    elif model_choice == "xgboost":
        phishing_pct = xgb_result["phishing_probability"]
        active_model = "XGBoost"
    else:
        phishing_pct = round(
            (rf_result["phishing_probability"] + xgb_result["phishing_probability"]) / 2.0,
            2,
        )
        active_model = "Ensemble (Random Forest + XGBoost)"

    is_phishing = phishing_pct >= 50.0
    if phishing_pct >= 75.0:
        risk_level = "High"
    elif phishing_pct >= 40.0:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    confidence = round(phishing_pct if is_phishing else (100.0 - phishing_pct), 2)

    return {
        "url": str(url).strip(),
        "active_model": active_model,
        "verdict": "Phishing" if is_phishing else "Legitimate",
        "is_phishing": is_phishing,
        "risk_score": phishing_pct,
        "risk_level": risk_level,
        "confidence": confidence,
        "models": {
            "random_forest": rf_result,
            "xgboost": xgb_result,
        },
        "features": features,
    }


def get_model_metrics():
    """Load saved validation metrics if available."""
    if not COMPARISON_PATH.exists():
        return []
    df = pd.read_csv(COMPARISON_PATH)
    records = []
    for _, row in df.iterrows():
        records.append({
            "model": str(row["Model"]),
            "accuracy": round(float(row["Accuracy"]) * 100, 2),
            "precision": round(float(row["Phishing Precision"]) * 100, 2),
            "recall": round(float(row["Phishing Recall"]) * 100, 2),
            "f1_score": round(float(row["Phishing F1-score"]) * 100, 2),
            "roc_auc": round(float(row["ROC-AUC"]), 4),
            "fpr": round(float(row["False Positive Rate"]) * 100, 3),
        })
    return records
