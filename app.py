"""Streamlit UI for the PhishGuard URL inspection dashboard."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.database import get_recent_scans, record_scan
from src.explainability import FEATURE_DESCRIPTIONS, explain_prediction
from src.prediction import get_model_metrics, load_models, predict_url


BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"
MODEL_OPTIONS = {
    "Ensemble (Random Forest + XGBoost)": "ensemble",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
}

st.set_page_config(
    page_title="PhishGuard | URL Scanner",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_models():
    """Load the trusted model artifacts once for all Streamlit sessions."""
    return load_models()


st.title("PhishGuard", icon=":material/security:")
st.caption(
    "Inspect suspicious URLs with machine learning. Scanning uses URL text only "
    "and never visits the submitted website."
)

with st.sidebar:
    st.header("Scanner settings")
    selected_model = st.selectbox("Scoring model", list(MODEL_OPTIONS))
    model_choice = MODEL_OPTIONS[selected_model]
    st.info("A phishing score is a risk estimate, not a guarantee. Treat unknown links cautiously.")

selected_section = st.segmented_control(
    "Dashboard section",
    ["Scan URL", "Bulk scan", "History", "Model performance"],
    default="Scan URL",
    key="dashboard_section",
)

if selected_section == "Scan URL":
    st.subheader("Check one URL")
    with st.form("single_scan_form"):
        url = st.text_input(
            "URL to inspect",
            key="single_url",
            placeholder="https://example.com/login",
        )
        scan_submitted = st.form_submit_button(
            "Analyze URL",
            type="primary",
            key="scan_url",
        )

    if scan_submitted:
        st.session_state["single_result"] = None
        try:
            result = predict_url(url, model_choice=model_choice)
        except ValueError as exc:
            st.error(str(exc), title="Invalid URL")
        else:
            record_scan(result)
            st.session_state["single_result"] = result

    result = st.session_state.get("single_result")
    if result:
        st.divider()
        st.subheader("Scan result")
        status = st.error if result["is_phishing"] else st.success
        status(
            f"{result['verdict']} · {result['risk_level']} risk",
            title="Scan result",
        )
        st.write(result["url"])

        score_col, confidence_col, model_col = st.columns(3)
        score_col.metric("Phishing risk", f"{result['risk_score']:.2f}%")
        confidence_col.metric("Confidence", f"{result['confidence']:.2f}%")
        model_col.metric("Scoring model", result["active_model"])
        st.progress(result["risk_score"] / 100.0)

        rf_col, xgb_col = st.columns(2)
        rf_col.metric(
            "Random Forest",
            f"{result['models']['random_forest']['phishing_probability']:.2f}% phishing",
        )
        xgb_col.metric(
            "XGBoost",
            f"{result['models']['xgboost']['phishing_probability']:.2f}% phishing",
        )

        rf_model, _ = get_models()
        explanation = explain_prediction(result["features"], rf_model)
        with st.expander("Why did the model score it this way?", expanded=True):
            if explanation["signals"]:
                for signal in explanation["signals"]:
                    message = f"**{signal['title']}** — {signal['detail']}"
                    if signal["severity"] == "high":
                        st.error(message)
                    elif signal["severity"] in {"medium", "info"}:
                        st.warning(message)
                    else:
                        st.success(message)
            else:
                st.info("No notable URL signals were detected.")

            if explanation["top_features"]:
                top_features = pd.DataFrame(explanation["top_features"])
                top_features = top_features.rename(
                    columns={
                        "feature": "Feature",
                        "label": "Description",
                        "importance": "Importance (%)",
                        "value": "URL value",
                    }
                )
                st.dataframe(
                    top_features,
                    hide_index=True,
                    alt="Most influential URL features for the scan",
                )

        with st.expander("All extracted URL features"):
            feature_rows = [
                {
                    "Feature": name,
                    "Description": FEATURE_DESCRIPTIONS.get(name, name),
                    "Value": value,
                }
                for name, value in result["features"].items()
            ]
            st.dataframe(
                pd.DataFrame(feature_rows),
                hide_index=True,
                alt="All extracted URL features for the scan",
            )

if selected_section == "Bulk scan":
    st.subheader("Analyze multiple URLs")
    st.caption("Enter one URL per line. A single batch is limited to 50 URLs.")
    with st.form("bulk_scan_form"):
        bulk_input = st.text_area(
            "URLs",
            key="bulk_urls",
            height=180,
            placeholder="https://example.com\nhttp://suspicious.example/login",
        )
        bulk_submitted = st.form_submit_button("Analyze batch", type="primary")

    if bulk_submitted:
        urls = [line.strip() for line in bulk_input.splitlines() if line.strip()]
        if not urls:
            st.error("Enter at least one URL.", title="No URLs entered")
        elif len(urls) > 50:
            st.error(
                f"This batch has {len(urls)} URLs. The limit is 50.",
                title="Batch is too large",
            )
        else:
            rows = []
            progress = st.progress(0.0, text="Analyzing URLs")
            for index, item_url in enumerate(urls, start=1):
                try:
                    item_result = predict_url(item_url, model_choice=model_choice)
                except ValueError as exc:
                    rows.append({"URL": item_url, "Status": "Invalid URL", "Error": str(exc)})
                else:
                    record_scan(item_result)
                    rows.append(
                        {
                            "URL": item_result["url"],
                            "Status": item_result["verdict"],
                            "Risk level": item_result["risk_level"],
                            "Phishing risk (%)": item_result["risk_score"],
                        }
                    )
                progress.progress(index / len(urls), text=f"Analyzed {index} of {len(urls)}")
            st.session_state["bulk_results"] = rows

    bulk_results = st.session_state.get("bulk_results", [])
    if bulk_results:
        bulk_df = pd.DataFrame(bulk_results)
        st.dataframe(
            bulk_df,
            hide_index=True,
            alt="Results for the submitted URL batch",
        )
        st.download_button(
            "Download results as CSV",
            data=bulk_df.to_csv(index=False).encode("utf-8"),
            file_name="phishguard_scan_results.csv",
            mime="text/csv",
        )

if selected_section == "History":
    st.subheader("Recent scans")
    history_data = get_recent_scans(limit=100)
    stats = history_data["stats"]
    total_col, phishing_col, legitimate_col = st.columns(3)
    total_col.metric("Total scans", stats["total_scans"])
    phishing_col.metric("Flagged phishing", stats["phishing_count"])
    legitimate_col.metric("Flagged legitimate", stats["legitimate_count"])

    if history_data["history"]:
        history_df = pd.DataFrame(history_data["history"])
        st.dataframe(
            history_df,
            hide_index=True,
            alt="Recent URL scans and their classification results",
        )
    else:
        st.info("No scans have been saved yet.")
    st.caption(
        "History is stored in the app's local SQLite database. Streamlit Community Cloud "
        "may clear local files when the app is restarted or redeployed."
    )

if selected_section == "Model performance":
    st.subheader("Validation performance")
    metrics = get_model_metrics()
    if metrics:
        metrics_df = pd.DataFrame(metrics).rename(
            columns={
                "model": "Model",
                "accuracy": "Accuracy (%)",
                "precision": "Phishing precision (%)",
                "recall": "Phishing recall (%)",
                "f1_score": "Phishing F1 (%)",
                "roc_auc": "ROC-AUC",
                "fpr": "False positive rate (%)",
            }
        )
        st.dataframe(
            metrics_df,
            hide_index=True,
            alt="Validation metrics for the trained phishing detection models",
        )
    else:
        st.info("Validation metrics are not available.")

    figure_files = [
        (
            "model_comparison.png",
            "Model comparison",
            "Comparison of validation scores for the trained classifiers",
        ),
        (
            "roc_curve_comparison.png",
            "ROC curve comparison",
            "Validation true-positive and false-positive rates across thresholds",
        ),
        (
            "random_forest_confusion_matrix.png",
            "Random Forest confusion matrix",
            "Random Forest validation counts for phishing and legitimate URLs",
        ),
        (
            "xgboost_confusion_matrix.png",
            "XGBoost confusion matrix",
            "XGBoost validation counts for phishing and legitimate URLs",
        ),
    ]
    for filename, caption, image_alt in figure_files:
        figure_path = FIGURES_DIR / filename
        if figure_path.is_file():
            st.image(
                str(figure_path),
                caption=caption,
                alt=image_alt,
                width="stretch",
            )
