
"""
PhishGuard - Random Forest vs XGBoost Comparison

Evaluate both trained models on the same validation dataset.
Phishing label = 0
Legitimate label = 1
"""

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "splits"

MODEL_DIR = BASE_DIR / "models"

VALIDATION_PATH = DATA_DIR / "validation.csv"

RF_PATH = MODEL_DIR / "random_forest.joblib"

XGB_PATH = MODEL_DIR / "xgboost.joblib"

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "model_comparison.csv"
)


# ==========================================
# 2. EVALUATION FUNCTION
# ==========================================

def evaluate_single_model(model, X_val, y_val, model_name):

    print(f"\n========== {model_name} ==========\n")

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)

    phishing_index = list(model.classes_).index(0)

    phishing_probabilities = probabilities[
        :, phishing_index
    ]

    # Convert phishing label 0 into positive class 1
    actual_phishing = (y_val == 0).astype(int)

    predicted_phishing = (predictions == 0).astype(int)

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        actual_phishing,
        predicted_phishing,
        zero_division=0
    )

    recall = recall_score(
        actual_phishing,
        predicted_phishing,
        zero_division=0
    )

    f1 = f1_score(
        actual_phishing,
        predicted_phishing,
        zero_division=0
    )

    auc = roc_auc_score(
        actual_phishing,
        phishing_probabilities
    )

    # Matrix order:
    # [[TP, FN],
    #  [FP, TN]]

    cm = confusion_matrix(
        actual_phishing,
        predicted_phishing,
        labels=[1, 0]
    )

    tp, fn = cm[0]

    fp, tn = cm[1]

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    print("Accuracy:", round(accuracy, 4))

    print("Phishing Precision:", round(precision, 4))

    print("Phishing Recall:", round(recall, 4))

    print("Phishing F1-score:", round(f1, 4))

    print("ROC-AUC:", round(auc, 4))

    print("False Positive Rate:", round(fpr, 4))

    print("\nConfusion Matrix:")

    print(cm)

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1-score": f1,
        "ROC-AUC": auc,
        "False Positive Rate": fpr
    }


# ==========================================
# 3. MAIN COMPARISON
# ==========================================

def compare_models():

    print("\n========== PHISHGUARD MODEL COMPARISON ==========\n")

    # Check files
    required_files = [
        VALIDATION_PATH,
        RF_PATH,
        XGB_PATH
    ]

    for file in required_files:

        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    # Load validation dataset
    val_df = pd.read_csv(VALIDATION_PATH)

    feature_columns = [
        column for column in val_df.columns
        if column != "label"
    ]

    X_val = val_df[feature_columns]

    y_val = val_df["label"].astype(int)

    if not y_val.isin([0, 1]).all():
        raise ValueError("Invalid validation labels.")

    if not np.isfinite(X_val.to_numpy()).all():
        raise ValueError("Invalid validation features.")

    print("Validation records:", len(X_val))

    print("Features:", len(feature_columns))

    # Load trained models
    print("\nLoading Random Forest...")

    rf_model = joblib.load(RF_PATH)

    print("Loading XGBoost...")

    xgb_model = joblib.load(XGB_PATH)

    # Evaluate both models
    rf_results = evaluate_single_model(
        rf_model,
        X_val,
        y_val,
        "Random Forest"
    )

    xgb_results = evaluate_single_model(
        xgb_model,
        X_val,
        y_val,
        "XGBoost"
    )

    # Create comparison table
    comparison = pd.DataFrame([
        rf_results,
        xgb_results
    ])

    print("\n========== FINAL MODEL COMPARISON ==========\n")

    print(comparison.round(4).to_string(index=False))

    # Save comparison
    comparison.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nComparison saved successfully!")

    print("Saved location:", OUTPUT_PATH)

    print("\n========== COMPARISON COMPLETED ==========\n")


if __name__ == "__main__":

    try:
        compare_models()

    except Exception as error:

        print("\nERROR:", error)
