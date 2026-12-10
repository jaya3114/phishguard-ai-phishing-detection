
"""
PhishGuard - Model Performance Visualization

Creates:
1. Random Forest Confusion Matrix
2. XGBoost Confusion Matrix
3. ROC Curve Comparison
4. Random Forest Feature Importance
5. XGBoost Feature Importance
6. Model Performance Comparison
"""

import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "splits"

MODEL_DIR = BASE_DIR / "models"

FIGURE_DIR = BASE_DIR / "reports" / "figures"

VALIDATION_PATH = DATA_DIR / "validation.csv"

COMPARISON_PATH = (
    BASE_DIR / "data" / "processed"
    / "model_comparison.csv"
)

RF_PATH = MODEL_DIR / "random_forest.joblib"

XGB_PATH = MODEL_DIR / "xgboost.joblib"

BACKGROUND = "#07110b"
SURFACE = "#0b1910"
BORDER = "#35513a"
TEXT = "#ecfdf5"
MUTED = "#9ab7a1"
LIME = "#a3e635"
EMERALD = "#22c55e"
MODEL_COLORS = [LIME, EMERALD]
CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "phishguard",
    ["#102318", "#286b3b", LIME],
)

plt.rcParams.update({
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": BACKGROUND,
    "savefig.edgecolor": BACKGROUND,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": BORDER,
    "legend.facecolor": SURFACE,
    "legend.edgecolor": BORDER,
    "legend.labelcolor": TEXT,
})


def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color(BORDER)


# ==========================================
# 2. LOAD DATA AND MODELS
# ==========================================

def load_resources():

    print("\n========== LOADING RESOURCES ==========\n")

    required_files = [
        VALIDATION_PATH,
        RF_PATH,
        XGB_PATH,
        COMPARISON_PATH
    ]

    for file in required_files:

        if not file.exists():

            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    df = pd.read_csv(VALIDATION_PATH)

    comparison = pd.read_csv(COMPARISON_PATH)

    feature_columns = [
        column for column in df.columns
        if column != "label"
    ]

    X_val = df[feature_columns]

    y_val = (df["label"].astype(int) == 0).astype(int)

    rf_model = joblib.load(RF_PATH)

    xgb_model = joblib.load(XGB_PATH)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Validation data loaded.")

    print("Both models loaded.")

    print("Total validation records:", len(df))

    print("Features:", len(feature_columns))

    return (
        X_val,
        y_val,
        feature_columns,
        rf_model,
        xgb_model,
        comparison
    )


# ==========================================
# 3. CONFUSION MATRIX
# ==========================================

def create_confusion_matrix(
    model,
    X_val,
    y_val,
    model_name,
    filename
):

    predictions = model.predict(X_val)

    # Predictions converted to phishing-positive labels
    phishing_predictions = (
        predictions == 0
    ).astype(int)

    cm = confusion_matrix(
        y_val,
        phishing_predictions,
        labels=[1, 0]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Phishing", "Legitimate"]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap=CONFUSION_CMAP,
        values_format="d",
        colorbar=False
    )
    _style_axes(ax)
    for label, value in zip(display.text_.ravel(), cm.ravel()):
        label.set_color(BACKGROUND if value >= cm.max() / 2 else TEXT)
        label.set_fontweight("bold")

    ax.set_title(
        f"{model_name} - Confusion Matrix",
        fontsize=14,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print(f"{model_name} confusion matrix saved.")


# ==========================================
# 4. ROC CURVE COMPARISON
# ==========================================

def create_roc_curve(
    rf_model,
    xgb_model,
    X_val,
    y_val
):

    fig, ax = plt.subplots(figsize=(9, 7))

    models = [
        ("Random Forest", rf_model),
        ("XGBoost", xgb_model)
    ]

    for (name, model), color in zip(models, MODEL_COLORS):

        classes = list(model.classes_)

        phishing_index = classes.index(0)

        probabilities = model.predict_proba(
            X_val
        )[:, phishing_index]

        fpr, tpr, thresholds = roc_curve(
            y_val,
            probabilities
        )

        auc = roc_auc_score(
            y_val,
            probabilities
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=color,
            label=f"{name} (AUC = {auc:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=MUTED,
        label="Random Classifier"
    )

    ax.set_title(
        "ROC Curve - Model Comparison",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.legend()

    _style_axes(ax)
    ax.grid(alpha=0.35)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "roc_curve_comparison.png",
        dpi=300,
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print("ROC curve comparison saved.")


# ==========================================
# 5. FEATURE IMPORTANCE
# ==========================================

def create_feature_importance(
    model,
    feature_columns,
    model_name,
    filename
):

    importance = pd.DataFrame({

        "Feature": feature_columns,

        "Importance": model.feature_importances_

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        importance["Feature"],
        importance["Importance"],
        color=LIME,
        edgecolor=EMERALD,
        linewidth=0.4,
    )

    ax.set_title(
        f"{model_name} - Feature Importance",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Importance Score")

    ax.set_ylabel("URL Features")

    _style_axes(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.35)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print(f"{model_name} feature importance saved.")

    # Save numerical importance values
    importance.sort_values(
        by="Importance",
        ascending=False
    ).to_csv(
        FIGURE_DIR / filename.replace(".png", ".csv"),
        index=False
    )


# ==========================================
# 6. MODEL COMPARISON CHART
# ==========================================

def create_model_comparison(comparison):

    metrics = [
        "Accuracy",
        "Phishing Precision",
        "Phishing Recall",
        "Phishing F1-score",
        "ROC-AUC",
        "False Positive Rate"
    ]

    required_columns = ["Model"] + metrics

    missing_columns = [
        column for column in required_columns
        if column not in comparison.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Comparison columns missing: {missing_columns}"
        )

    # Use a separate chart for each metric
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):

        ax.bar(
            comparison["Model"],
            comparison[metric],
            color=MODEL_COLORS[:len(comparison)],
            edgecolor=BACKGROUND,
            linewidth=0.5,
        )

        ax.set_title(metric, fontweight="bold")

        ax.set_ylim(0, 1.05)

        ax.grid(
            axis="y",
            alpha=0.35
        )

        ax.tick_params(
            axis="x",
            rotation=10,
            colors=MUTED
        )
        _style_axes(ax)
        ax.set_axisbelow(True)

    fig.suptitle(
        "PhishGuard - ML Model Performance Comparison",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print("Model comparison chart saved.")


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

def main():

    try:

        print("\n========== PHISHGUARD VISUALIZATION ==========\n")

        (
            X_val,
            y_val,
            feature_columns,
            rf_model,
            xgb_model,
            comparison
        ) = load_resources()

        create_confusion_matrix(
            rf_model,
            X_val,
            y_val,
            "Random Forest",
            "random_forest_confusion_matrix.png"
        )

        create_confusion_matrix(
            xgb_model,
            X_val,
            y_val,
            "XGBoost",
            "xgboost_confusion_matrix.png"
        )

        create_roc_curve(
            rf_model,
            xgb_model,
            X_val,
            y_val
        )

        create_feature_importance(
            rf_model,
            feature_columns,
            "Random Forest",
            "random_forest_feature_importance.png"
        )

        create_feature_importance(
            xgb_model,
            feature_columns,
            "XGBoost",
            "xgboost_feature_importance.png"
        )

        create_model_comparison(comparison)

        print("\n========== ALL VISUALIZATIONS SAVED ==========\n")

        print("Output folder:", FIGURE_DIR)

        print("\nVisualization completed successfully!")

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":

    main()
