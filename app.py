"""Streamlit UI for the PhishGuard URL inspection dashboard."""

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from src.database import get_recent_scans, record_scan
from src.explainability import FEATURE_DESCRIPTIONS, explain_prediction
from src.prediction import get_model_metrics, load_models, predict_url


BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"
BACKGROUND_SVG = BASE_DIR / "static" / "phishguard-cyber-background.svg"
BACKGROUND_DATA_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(BACKGROUND_SVG.read_bytes()).decode("ascii")
)
MODEL_OPTIONS = {
    "Ensemble (Random Forest + XGBoost)": "ensemble",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
}

st.set_page_config(
    page_title="PhishGuard | Cybersecurity Dashboard",
    page_icon=":material/security:",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --pg-950: #020904;
        --pg-900: #031006;
        --pg-850: #061B09;
        --pg-800: #061B09;
        --pg-700: #0A2D0E;
        --pg-600: #1A5B20;
        --pg-500: #238A2B;
        --pg-400: #42D61F;
        --pg-300: #8CFF38;
        --pg-100: #D7FFC0;
    }
    .stApp {
        background-color: var(--pg-900);
        background-image:
            linear-gradient(180deg, rgba(3, 16, 6, 0.20), rgba(3, 16, 6, 0.34)),
            url("__PHISHGUARD_BACKGROUND__");
        background-position: center top;
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: var(--pg-100);
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2.3rem;
        padding-bottom: 3rem;
    }
    section[data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 50% 0%, rgba(35, 138, 43, 0.16), transparent 45%),
            linear-gradient(180deg, var(--pg-950) 0%, var(--pg-850) 70%, var(--pg-900) 100%);
        border-right: 1px solid rgba(140, 255, 56, 0.30);
    }
    section[data-testid="stSidebar"] [data-testid="stHeader"] {
        background: transparent;
    }
    h1, h2, h3, p, label, li {
        letter-spacing: -0.035em;
    }
    h1, h2, h3, [data-testid="stMarkdownContainer"] {
        color: var(--pg-100);
    }
    .sidebar-brand {
        padding: 0.7rem 0 1.2rem;
        border-bottom: 1px solid rgba(140, 255, 56, 0.25);
        margin-bottom: 1.3rem;
    }
    .brand-name {
        margin: 0.55rem 0 0;
        color: var(--pg-100);
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.06em;
    }
    .brand-name span {
        color: var(--pg-300);
    }
    .brand-tagline, .sidebar-label, .eyebrow {
        color: var(--pg-300);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.15em;
    }
    .brand-tagline {
        margin-top: 0.2rem;
    }
    .sidebar-label {
        margin: 0.4rem 0 0.65rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.4rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.58rem 0.7rem;
        border: 1px solid transparent;
        border-radius: 0.75rem;
        transition: background 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        border-color: rgba(140, 255, 56, 0.65);
        background: linear-gradient(100deg, var(--pg-600), var(--pg-500));
        box-shadow: 0 0 18px rgba(140, 255, 56, 0.20);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        border-color: rgba(140, 255, 56, 0.36);
        background-color: rgba(26, 91, 32, 0.42);
    }
    .page-heading {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 1rem;
        margin: 0 0 1.5rem;
        padding: 0.2rem 0 1.1rem;
        border-bottom: 1px solid rgba(140, 255, 56, 0.2);
    }
    .page-heading h1 {
        margin: 0.3rem 0 0;
        color: var(--pg-100);
        font-size: clamp(1.8rem, 4vw, 2.6rem);
        letter-spacing: -0.055em;
    }
    .page-heading p {
        margin: 0.45rem 0 0;
        color: var(--pg-100);
        opacity: 0.78;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(140, 255, 56, 0.30);
        border-radius: 1rem;
        background: linear-gradient(145deg, rgba(10, 45, 14, 0.72), rgba(6, 27, 9, 0.86));
        box-shadow: 0 10px 28px rgba(2, 9, 4, 0.45);
        backdrop-filter: blur(12px);
    }
    div[data-testid="stMetric"] {
        padding: 0.9rem 1rem;
        border: 1px solid rgba(140, 255, 56, 0.22);
        border-radius: 0.9rem;
        background: rgba(6, 27, 9, 0.78);
    }
    div[data-testid="stMetricLabel"] {
        color: var(--pg-100);
        opacity: 0.75;
    }
    div[data-testid="stMetricValue"] {
        color: var(--pg-300);
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        border: 1px solid var(--pg-100);
        border-radius: 0.75rem;
        background: linear-gradient(180deg, var(--pg-300) 0%, var(--pg-400) 100%);
        color: var(--pg-950);
        font-weight: 800;
        box-shadow: 0 0 18px rgba(140, 255, 56, 0.26);
        transition: transform 150ms ease, box-shadow 150ms ease;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {
        border-color: var(--pg-100);
        box-shadow: 0 0 26px rgba(140, 255, 56, 0.42);
        transform: translateY(-1px);
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stDateInput"] input {
        border-color: rgba(140, 255, 56, 0.38);
        border-radius: 0.7rem;
        background: var(--pg-850);
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stFileUploader"] section {
        border-color: rgba(140, 255, 56, 0.38);
        border-radius: 0.7rem;
        background-color: var(--pg-850);
    }
    [data-testid="stAlert"] {
        border-color: rgba(140, 255, 56, 0.38);
        background: rgba(10, 45, 14, 0.82);
        color: var(--pg-100);
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid rgba(140, 255, 56, 0.22);
        border-radius: 0.85rem;
        overflow: hidden;
    }
    @media (max-width: 700px) {
        .block-container {
            padding: 1.4rem 1rem 2rem;
        }
        .page-heading {
            flex-direction: column;
        }
        div[data-testid="stMetric"] {
            padding: 0.7rem;
        }
    }
    </style>
    """.replace("__PHISHGUARD_BACKGROUND__", BACKGROUND_DATA_URI),
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models():
    """Load the trusted model artifacts once for all Streamlit sessions."""
    return load_models()


with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-name">Phish<span>Guard</span></div>
            <div class="brand-tagline">URL THREAT DEFENSE</div>
        </div>
        <div class="sidebar-label">WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )
    section_icons = {
        "Scan URL": "search",
        "Bulk Scan": "layers",
        "History": "history",
        "Model Performance": "monitoring",
    }
    selected_section = st.radio(
        "Workspace",
        list(section_icons),
        format_func=lambda section: f":material/{section_icons[section]}:  {section}",
        key="dashboard_section",
        label_visibility="collapsed",
    )
    st.divider()
    st.header("Scanner settings", divider="green")
    selected_model = st.selectbox("Scoring model", list(MODEL_OPTIONS))
    model_choice = MODEL_OPTIONS[selected_model]
    st.info("A phishing score is a risk estimate, not a guarantee. Treat unknown links cautiously.")

section_details = {
    "Scan URL": (
        "URL INSPECTION",
        "Check a suspicious link with our trained phishing classifiers.",
    ),
    "Bulk Scan": (
        "BATCH ANALYSIS",
        "Upload a CSV or paste multiple URLs for a single risk review.",
    ),
    "History": (
        "SCAN RECORDS",
        "Search, filter and review saved URL inspections.",
    ),
    "Model Performance": (
        "VALIDATION INSIGHTS",
        "Review actual validation metrics and model diagnostics.",
    ),
}
eyebrow, description = section_details[selected_section]
st.markdown(
    f"""
    <div class="page-heading">
        <div>
            <div class="eyebrow">{eyebrow}</div>
            <h1>{selected_section}</h1>
            <p>{description}</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if selected_section == "Scan URL":
    with st.container(border=True):
        st.subheader("Check one URL")
        st.caption("Paste a link below to get a fast, explainable risk assessment.")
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
        with st.container(border=True):
            st.subheader("Prediction details")
            verdict_col, risk_col, confidence_col = st.columns(3)
            verdict_col.metric("Prediction", result["verdict"])
            risk_col.metric("Risk level", result["risk_level"])
            confidence_col.metric("Confidence", f"{result['confidence']:.2f}%")
            st.caption(result["url"])

            probability_col, model_col = st.columns([2, 1])
            probability_col.metric("Phishing probability", f"{result['risk_score']:.2f}%")
            model_col.metric("Scoring model", result["active_model"])
            probability_col.progress(result["risk_score"] / 100.0)

            rf_col, xgb_col = st.columns(2)
            rf_col.metric(
                "Random Forest probability",
                f"{result['models']['random_forest']['phishing_probability']:.2f}%",
            )
            xgb_col.metric(
                "XGBoost probability",
                f"{result['models']['xgboost']['phishing_probability']:.2f}%",
            )

        rf_model, _ = get_models()
        explanation = explain_prediction(result["features"], rf_model)
        with st.container(border=True):
            st.subheader("Detection indicators")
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

if selected_section == "Bulk Scan":
    with st.container(border=True):
        st.subheader("Analyze multiple URLs")
        st.caption("Upload a CSV with a URL column or paste one URL per line. Limit: 50 URLs per batch.")
        input_method = st.radio(
            "Bulk input method",
            ["Paste URLs", "Upload CSV"],
            horizontal=True,
            key="bulk_input_method",
        )
        candidate_urls = []
        input_error = None

        if input_method == "Upload CSV":
            uploaded_csv = st.file_uploader(
                "Choose a CSV file",
                type=["csv"],
                help="The CSV must include a column named URL.",
                key="bulk_csv_upload",
            )
            if uploaded_csv is not None:
                try:
                    uploaded_df = pd.read_csv(uploaded_csv)
                except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                    input_error = f"Could not read the uploaded CSV: {exc}"
                else:
                    url_column = next(
                        (
                            column
                            for column in uploaded_df.columns
                            if str(column).strip().casefold() == "url"
                        ),
                        None,
                    )
                    if url_column is None:
                        input_error = "The uploaded CSV must include a column named URL."
                    else:
                        candidate_urls = (
                            uploaded_df[url_column]
                            .dropna()
                            .astype(str)
                            .str.strip()
                            .tolist()
                        )
        else:
            bulk_input = st.text_area(
                "URLs",
                key="bulk_urls",
                height=180,
                placeholder="https://example.com\nhttp://suspicious.example/login",
            )
            candidate_urls = [line.strip() for line in bulk_input.splitlines() if line.strip()]

        bulk_submitted = st.button(
            "Analyze batch",
            type="primary",
            key="bulk_scan",
        )

    if bulk_submitted:
        st.session_state["bulk_results"] = []
        if input_error:
            st.error(input_error, title="Invalid CSV")
        elif not candidate_urls:
            st.error("Enter or upload at least one URL.", title="No URLs entered")
        elif len(candidate_urls) > 50:
            st.error(
                f"This batch has {len(candidate_urls)} URLs. The limit is 50.",
                title="Batch is too large",
            )
        else:
            rows = []
            progress = st.progress(0.0, text="Analyzing URLs")
            for index, item_url in enumerate(candidate_urls, start=1):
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
                progress.progress(index / len(candidate_urls), text=f"Analyzed {index} of {len(candidate_urls)}")
            st.session_state["bulk_results"] = rows

    bulk_results = st.session_state.get("bulk_results", [])
    if bulk_results:
        bulk_df = pd.DataFrame(bulk_results)
        risk_scores = pd.to_numeric(
            bulk_df.get(
                "Phishing risk (%)",
                pd.Series(index=bulk_df.index, dtype="float64"),
            ),
            errors="coerce",
        )
        successful_results = bulk_df.loc[risk_scores.notna()].copy()
        phishing_count = int((successful_results["Status"] == "Phishing").sum())
        legitimate_count = int((successful_results["Status"] == "Legitimate").sum())
        invalid_count = len(bulk_df) - len(successful_results)
        summary_cols = st.columns(4)
        summary_cols[0].metric("URLs analyzed", len(successful_results), border=True)
        summary_cols[1].metric("Phishing flagged", phishing_count, border=True)
        summary_cols[2].metric("Legitimate", legitimate_count, border=True)
        summary_cols[3].metric("Invalid URLs", invalid_count, border=True)
        if "Phishing risk (%)" in bulk_df:
            risk_chart_data = bulk_df.copy()
            risk_chart_data["Phishing risk (%)"] = pd.to_numeric(
                risk_chart_data["Phishing risk (%)"],
                errors="coerce",
            )
            risk_chart_data = risk_chart_data.dropna(subset=["Phishing risk (%)"])
            if not risk_chart_data.empty:
                st.subheader("Batch risk overview")
                st.bar_chart(
                    risk_chart_data,
                    x="Phishing risk (%)",
                    y="URL",
                    horizontal=True,
                    sort="-Phishing risk (%)",
                    color="#8CFF38",
                    height=min(460, 160 + len(risk_chart_data) * 24),
                    alt="Phishing risk scores for valid URLs in this batch, sorted highest first",
                )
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
    st.subheader("Saved scan records")
    history_data = get_recent_scans(limit=None)
    history_df = pd.DataFrame(history_data["history"])
    if not history_df.empty:
        history_df["Date"] = pd.to_datetime(
            history_df["scanned_at"].str.replace(" UTC", "", regex=False),
            utc=True,
            errors="coerce",
        ).dt.strftime("%Y-%m-%d %H:%M UTC")

    with st.container(border=True):
        st.markdown("#### Search and filters")
        search_col, verdict_col, risk_col, model_col = st.columns([2, 1, 1, 1])
        search_query = search_col.text_input("Search URL", key="history_search")
        verdict_filter = verdict_col.selectbox(
            "Prediction",
            ["All predictions", "Phishing", "Legitimate"],
            key="history_verdict_filter",
        )
        risk_filter = risk_col.selectbox(
            "Risk level",
            ["All risk levels", "High", "Medium", "Low"],
            key="history_risk_filter",
        )
        history_models = (
            sorted(history_df["active_model"].dropna().unique().tolist())
            if not history_df.empty
            else []
        )
        model_filter = model_col.selectbox(
            "Scoring model",
            ["All models"] + history_models,
            key="history_model_filter",
        )

    filtered_history = history_df.copy()
    if not filtered_history.empty:
        if search_query:
            filtered_history = filtered_history.loc[
                filtered_history["url"].astype(str).str.contains(
                    search_query,
                    case=False,
                    regex=False,
                    na=False,
                )
            ]
        if verdict_filter != "All predictions":
            filtered_history = filtered_history.loc[filtered_history["verdict"] == verdict_filter]
        if risk_filter != "All risk levels":
            filtered_history = filtered_history.loc[filtered_history["risk_level"] == risk_filter]
        if model_filter != "All models":
            filtered_history = filtered_history.loc[filtered_history["active_model"] == model_filter]

    total_col, phishing_col, legitimate_col = st.columns(3)
    total_col.metric("Matching scans", len(filtered_history), border=True)
    phishing_col.metric(
        "Phishing flagged",
        int(filtered_history["is_phishing"].sum()) if not filtered_history.empty else 0,
        border=True,
    )
    legitimate_col.metric(
        "Legitimate",
        int((~filtered_history["is_phishing"]).sum()) if not filtered_history.empty else 0,
        border=True,
    )

    if not filtered_history.empty:
        scanned_dates = pd.to_datetime(
            filtered_history["scanned_at"].str.replace(" UTC", "", regex=False),
            utc=True,
            errors="coerce",
        )
        daily_activity = (
            filtered_history.assign(Date=scanned_dates.dt.strftime("%Y-%m-%d"))
            .dropna(subset=["Date"])
            .groupby("Date", as_index=False)
            .agg(
                Scans=("id", "count"),
                Phishing=("is_phishing", "sum"),
            )
            .sort_values("Date")
        )
        if not daily_activity.empty:
            st.subheader("Scan activity")
            st.bar_chart(
                daily_activity,
                x="Date",
                y=["Scans", "Phishing"],
                color=["#8CFF38", "#42D61F"],
                stack=False,
                alt="Daily URL scan volume and phishing detections",
            )

        display_history = filtered_history.rename(
            columns={
                "url": "URL",
                "verdict": "Prediction",
                "risk_score": "Risk score (%)",
                "risk_level": "Risk level",
                "active_model": "Scoring model",
            }
        )
        display_history["Risk score (%)"] = display_history["Risk score (%)"].round(2)
        display_history = display_history[
            ["Date", "URL", "Prediction", "Risk score (%)", "Risk level", "Scoring model"]
        ]
        st.dataframe(
            display_history,
            hide_index=True,
            alt="Saved URL scan records with prediction and risk details",
        )
        st.download_button(
            "Download filtered history",
            data=display_history.to_csv(index=False).encode("utf-8"),
            file_name="phishguard_scan_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No scan records match these filters.")
    st.caption(
        "History is stored in the app's local SQLite database. Streamlit Community Cloud "
        "may clear local files when the app is restarted or redeployed."
    )

if selected_section == "Model Performance":
    st.subheader("Validation performance")
    metrics = get_model_metrics()
    if metrics:
        selected_metrics = (
            metrics
            if model_choice == "ensemble"
            else [
                row
                for row in metrics
                if row["model"]
                == ("Random Forest" if model_choice == "random_forest" else "XGBoost")
            ]
        )
        for model_metrics in selected_metrics:
            with st.container(border=True):
                st.markdown(f"#### {model_metrics['model']} validation scores")
                metric_cols = st.columns(4)
                metric_cols[0].metric("Accuracy", f"{model_metrics['accuracy']:.2f}%")
                metric_cols[1].metric("Precision", f"{model_metrics['precision']:.2f}%")
                metric_cols[2].metric("Recall", f"{model_metrics['recall']:.2f}%")
                metric_cols[3].metric("F1-score", f"{model_metrics['f1_score']:.2f}%")

        chart_metrics = pd.DataFrame(selected_metrics).rename(
            columns={
                "model": "Model",
                "accuracy": "Accuracy (%)",
                "precision": "Precision (%)",
                "recall": "Recall (%)",
                "f1_score": "F1-score (%)",
            }
        )
        st.subheader("Model comparison")
        st.bar_chart(
            chart_metrics,
            x="Model",
            y=["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)"],
            color=["#8CFF38", "#42D61F", "#238A2B", "#1A5B20"],
            stack=False,
            alt="Validation accuracy, precision, recall and F1-score for the selected models",
        )
        comparison_table = pd.DataFrame(selected_metrics).rename(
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
            comparison_table[
                [
                    "Model",
                    "Accuracy (%)",
                    "Phishing precision (%)",
                    "Phishing recall (%)",
                    "Phishing F1 (%)",
                    "ROC-AUC",
                    "False positive rate (%)",
                ]
            ],
            hide_index=True,
            alt="All validation metrics for the selected phishing detection models",
        )
    else:
        st.info("Validation metrics are not available.")

    figure_files = []
    if model_choice == "ensemble":
        figure_files.extend(
            [
                ("random_forest_confusion_matrix.png", "Random Forest confusion matrix",
                 "Random Forest validation counts for phishing and legitimate URLs"),
                ("xgboost_confusion_matrix.png", "XGBoost confusion matrix",
                 "XGBoost validation counts for phishing and legitimate URLs"),
            ]
        )
    else:
        model_label = "Random Forest" if model_choice == "random_forest" else "XGBoost"
        model_filename = "random_forest" if model_choice == "random_forest" else "xgboost"
        figure_files.append(
            (
                f"{model_filename}_confusion_matrix.png",
                f"{model_label} confusion matrix",
                f"{model_label} validation counts for phishing and legitimate URLs",
            )
        )
    figure_files.append(
        (
            "roc_curve_comparison.png",
            "ROC curve comparison",
            "Validation true-positive and false-positive rates across thresholds",
        )
    )
    figure_cols = st.columns(2)
    for index, (filename, caption, image_alt) in enumerate(figure_files):
        figure_path = FIGURES_DIR / filename
        if figure_path.is_file():
            with figure_cols[index % 2]:
                st.image(
                    str(figure_path),
                    caption=caption,
                    alt=image_alt,
                    width="stretch",
                )
