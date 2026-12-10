
"""
PhishGuard - XGBoost Model Training

1. Load training and validation datasets.
2. Train XGBoost Classifier.
3. Evaluate model performance.
4. Calculate phishing detection metrics.
5. Save trained model using Joblib.
"""

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from xgboost import XGBClassifier

from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"

MODEL_DIR = BASE_DIR / "models"

TRAIN_PATH = SPLIT_DIR / "train.csv"

VALIDATION_PATH = SPLIT_DIR / "validation.csv"

MODEL_PATH = MODEL_DIR / "xgboost.joblib"


# ==========================================
# 2. LOAD DATASETS
# ==========================================

def load_data():

    print("\n========== LOADING XGBOOST DATASETS ==========\n")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError("Training dataset not found.")

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError("Validation dataset not found.")

    train_df = pd.read_csv(TRAIN_PATH)

    val_df = pd.read_csv(VALIDATION_PATH)

    feature_columns = [
        column for column in train_df.columns
        if column != "label"
    ]

    validation_features = [
        column for column in val_df.columns
        if column != "label"
    ]

    if set(feature_columns) != set(validation_features):
        raise ValueError("Training and validation features differ.")

    X_train = train_df[feature_columns]

    y_train = train_df["label"].astype(int)

    X_val = val_df[feature_columns]

    y_val = val_df["label"].astype(int)

    if not y_train.isin([0, 1]).all():
        raise ValueError("Invalid training labels.")

    if not y_val.isin([0, 1]).all():
        raise ValueError("Invalid validation labels.")

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError("Invalid training feature values.")

    if not np.isfinite(X_val.to_numpy()).all():
        raise ValueError("Invalid validation feature values.")

    print("Training records:", len(X_train))

    print("Validation records:", len(X_val))

    print("Numerical features:", len(feature_columns))

    return X_train, y_train, X_val, y_val


# ==========================================
# 3. TRAIN XGBOOST MODEL
# ==========================================

def train_xgboost(X_train, y_train, X_val, y_val):

    print("\n========== XGBOOST MODEL TRAINING ==========\n")

    model = XGBClassifier(

        n_estimators=300,

        max_depth=6,

        learning_rate=0.05,

        subsample=0.8,

        colsample_bytree=0.8,

        objective="binary:logistic",

        eval_metric="logloss",

        tree_method="hist",

        reg_lambda=1,

        random_state=42,

        n_jobs=-1,

        verbosity=1
    )

    # Balance the contribution of both classes
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    print("Training XGBoost... Please wait.")

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    print("\nXGBoost training completed!")

    return model


# ==========================================
# 4. MODEL EVALUATION
# ==========================================

def evaluate_model(model, X_val, y_val):

    print("\n========== XGBOOST EVALUATION ==========\n")

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)

    # Label 0 = Phishing
    phishing_index = list(model.classes_).index(0)

    phishing_probabilities = probabilities[
        :, phishing_index
    ]

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        pos_label=0,
        zero_division=0
    )

    auc = roc_auc_score(
        (y_val == 0).astype(int),
        phishing_probabilities
    )

    # Phishing is the positive class in this matrix
    cm = confusion_matrix(
        (y_val == 0).astype(int),
        (predictions == 0).astype(int)
    )

    true_positive, false_negative = cm[0]

    false_positive, true_negative = cm[1]

    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if (false_positive + true_negative) > 0
        else 0
    )

    print("Accuracy:", round(accuracy, 4))

    print("Phishing Precision:", round(precision, 4))

    print("Phishing Recall:", round(recall, 4))

    print("Phishing F1-Score:", round(f1, 4))

    print("ROC-AUC:", round(auc, 4))

    print(
        "False Positive Rate:",
        round(false_positive_rate, 4)
    )

    print("\nConfusion Matrix:")

    print(cm)

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_val,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0
        )
    )


# ==========================================
# 5. SAVE TRAINED MODEL
# ==========================================

def save_model(model):

    print("\n========== SAVING XGBOOST MODEL ==========\n")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    print("XGBoost model saved successfully!")

    print("Model location:", MODEL_PATH)


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

def main():

    try:

        X_train, y_train, X_val, y_val = load_data()

        model = train_xgboost(
            X_train,
            y_train,
            X_val,
            y_val
        )

        evaluate_model(
            model,
            X_val,
            y_val
        )

        save_model(model)

        print("\n========== XGBOOST COMPLETED ==========\n")

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":

    main()
