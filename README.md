# PhishGuard

PhishGuard is a local phishing-URL inspection dashboard. It extracts 21
lexical URL features, scores URLs with trained Random Forest and XGBoost
models, and saves scan history in a local SQLite database. Scanning is
performed from the URL text only; the app does not visit the submitted URL.

## Requirements

- Windows
- Python 3.13
- The trained model files in `models/`

The Python package versions are pinned in `requirements.txt` to match the
included model artifacts.

## Run locally

From the project directory, install the dependencies and start the app:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser. Keep the
terminal open while using the dashboard and press `Ctrl+C` to stop the server.
If port 8000 is already in use, choose another port:

```powershell
$env:PORT = "8001"
py -3.13 app.py
```

## Dashboard features

- Real-time URL inspection with ensemble, Random Forest, or XGBoost scoring
- Bulk scans of up to 50 URLs, with CSV export
- Model benchmarks, evaluation charts, and feature explanations
- Searchable scan history stored in `data/processed/scan_history.db`
- Dataset and engineered-feature summaries

## Run tests

```powershell
py -3.13 -m unittest discover -s tests -v
```

## Regenerate evaluation charts

```powershell
py -3.13 src\visualize_results.py
```
