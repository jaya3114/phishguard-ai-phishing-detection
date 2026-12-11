# PhishGuard

PhishGuard is a Streamlit dashboard for inspecting suspicious URLs with trained
Random Forest and XGBoost models. It extracts 21 URL features and scans the
submitted text only; it does not visit or download pages from submitted URLs.

## Run locally

Use Python 3.13 to match the included model artifacts:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run app.py
```

Streamlit opens the dashboard at `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Connect the GitHub repository `jaya3114/phishguard-ai-phishing-detection`.
2. Select the `main` branch and `app.py` as the app file.
3. In **Advanced settings**, choose Python 3.13 to match the trained models.
4. Deploy. Future pushes to `main` trigger a redeploy.

The app's scan history uses a local SQLite database. Community Cloud's local
filesystem is not durable, so history may be cleared when the app restarts or
is redeployed.

## Features

- Persistent sidebar navigation for URL scanning, batch scans, history, and model performance
- Single URL predictions with phishing probability, risk level, model probabilities, and detection indicators
- CSV upload or pasted URL batches with real model predictions, summaries, risk charts, and CSV downloads
- Searchable, filterable SQLite scan history with timestamps and risk details
- Dataset-based accuracy, precision, recall, F1-score, confusion matrices, and model charts
- Responsive glass-style dashboard with a nine-shade green digital-wave and shield background

The trained model files, evaluation figures, and small runtime metric files are
included in the repository. The large raw and intermediate datasets, local
database, and Python cache files are excluded.

## Run tests

```powershell
py -3.13 -m unittest discover -s tests -v
```

## Regenerate evaluation charts

```powershell
py -3.13 src\visualize_results.py
```
