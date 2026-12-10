"""
PhishGuard - Localhost Web Demo Server

Serves the PhishGuard web interface, evaluation figures, and JSON inference API
using Python's built-in ThreadingHTTPServer on http://localhost:8000.
"""

import importlib.util
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


def _ensure_ml_python():
    """Re-exec with Python 3.13 if the current interpreter lacks ML packages."""
    if os.environ.get("PHISHGUARD_REEXEC") == "1":
        return
    required = ("joblib", "sklearn", "xgboost", "pandas")
    if all(importlib.util.find_spec(pkg) is not None for pkg in required):
        return

    candidates = []
    local_py313 = (
        Path.home()
        / "AppData"
        / "Local"
        / "Programs"
        / "Python"
        / "Python313"
        / "python.exe"
    )
    if local_py313.is_file():
        candidates.append([str(local_py313)])
    if shutil.which("py"):
        candidates.append(["py", "-3.13"])

    for cmd in candidates:
        env = os.environ.copy()
        env["PHISHGUARD_REEXEC"] = "1"
        raise SystemExit(subprocess.call(cmd + sys.argv, env=env))


_ensure_ml_python()

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import clear_history, get_recent_scans, init_db, record_scan  # noqa: E402
from src.explainability import FEATURE_DESCRIPTIONS, explain_prediction  # noqa: E402
from src.prediction import get_model_metrics, load_models, predict_url  # noqa: E402

TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

SAMPLE_URLS = [
    {
        "label": "Google",
        "url": "https://www.google.com",
        "category": "legitimate",
    },
    {
        "label": "GitHub Repo",
        "url": "https://github.com/scikit-learn/scikit-learn",
        "category": "legitimate",
    },
    {
        "label": "Wikipedia",
        "url": "https://en.wikipedia.org/wiki/Phishing",
        "category": "legitimate",
    },
    {
        "label": "IP Login Trap",
        "url": "http://192.168.1.45/login/verify-account.php",
        "category": "phishing",
    },
    {
        "label": "PayPal Spoof",
        "url": "http://secure-paypal-login-update.xyz/account/verify?session=89342",
        "category": "phishing",
    },
    {
        "label": "Shortened Link",
        "url": "http://bit.ly/3xVerify-account-login",
        "category": "phishing",
    },
    {
        "label": "Punycode Homograph",
        "url": "http://xn--pple-43d.com/signin/recover-credential",
        "category": "phishing",
    },
]

EVALUATION_FIGURES = [
    {
        "file": "model_comparison.png",
        "title": "Model Performance Comparison",
        "caption": "Accuracy, Precision, Recall, F1, and ROC-AUC across classifiers.",
    },
    {
        "file": "roc_curve_comparison.png",
        "title": "ROC Curve Comparison",
        "caption": "Receiver Operating Characteristic curves on the validation set.",
    },
    {
        "file": "random_forest_confusion_matrix.png",
        "title": "Random Forest Confusion Matrix",
        "caption": "Validation classification breakdown for Random Forest.",
    },
    {
        "file": "xgboost_confusion_matrix.png",
        "title": "XGBoost Confusion Matrix",
        "caption": "Validation classification breakdown for XGBoost.",
    },
    {
        "file": "random_forest_feature_importance.png",
        "title": "Random Forest Feature Importance",
        "caption": "Top lexical features weighted by Random Forest.",
    },
    {
        "file": "xgboost_feature_importance.png",
        "title": "XGBoost Feature Importance",
        "caption": "Top lexical features weighted by XGBoost.",
    },
]


class PhishGuardHandler(BaseHTTPRequestHandler):
    """HTTP request handler for PhishGuard UI and prediction API."""

    server_version = "PhishGuardDemo/2.0"

    def log_message(self, format_str, *args):
        print(f"[PhishGuard] {self.address_string()} - {format_str % args}")

    def _send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path):
        if not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        content = file_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix == ".js":
            mime_type = "application/javascript"
        elif file_path.suffix == ".css":
            mime_type = "text/css"
        elif file_path.suffix == ".html":
            mime_type = "text/html"
        self.send_response(HTTPStatus.OK)
        content_type = mime_type or "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript")):
            content_type = f"{content_type}; charset=utf-8"
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid Content-Length header."}, HTTPStatus.BAD_REQUEST)
            return None

        if content_length <= 0 or content_length > 262144:
            self._send_json(
                {"error": "Request body must be a valid JSON payload."},
                HTTPStatus.BAD_REQUEST,
            )
            return None

        raw_body = self.rfile.read(content_length)
        try:
            return json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Malformed JSON payload."}, HTTPStatus.BAD_REQUEST)
            return None

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return

        if path == "/" or path == "/index.html":
            self._send_file(TEMPLATES_DIR / "index.html")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/"):].lstrip("/")
            candidate = (STATIC_DIR / rel).resolve()
            if not str(candidate).startswith(str(STATIC_DIR.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            self._send_file(candidate)
            return

        if path.startswith("/figures/"):
            rel = path[len("/figures/"):].lstrip("/")
            candidate = (FIGURES_DIR / rel).resolve()
            if not str(candidate).startswith(str(FIGURES_DIR.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            self._send_file(candidate)
            return

        if path == "/api/health":
            rf_model, _ = load_models()
            available_figures = []
            for figure in EVALUATION_FIGURES:
                figure_path = FIGURES_DIR / figure["file"]
                if figure_path.is_file():
                    available_figures.append({
                        **figure,
                        "version": figure_path.stat().st_mtime_ns,
                    })
            top_features = []
            if rf_model is not None and hasattr(rf_model, "feature_importances_"):
                pairs = sorted(
                    zip(rf_model.feature_names_in_, rf_model.feature_importances_),
                    key=lambda item: item[1],
                    reverse=True,
                )[:5]
                for name, imp in pairs:
                    top_features.append({
                        "feature": name,
                        "label": FEATURE_DESCRIPTIONS.get(name, name),
                        "importance": round(float(imp), 4),
                    })
            self._send_json({
                "status": "ok",
                "port": self.server.server_port,
                "models_loaded": rf_model is not None,
                "metrics": get_model_metrics(),
                "figures": available_figures,
                "top_features": top_features,
            })
            return

        if path == "/api/samples":
            self._send_json({"samples": SAMPLE_URLS})
            return

        if path == "/api/history":
            self._send_json(get_recent_scans(limit=100))
            return

        if path == "/api/dataset":
            self._send_json(self._build_dataset_payload())
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/history":
            clear_history()
            self._send_json({"status": "cleared", **get_recent_scans(limit=15)})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            self._handle_predict()
            return
        if parsed.path == "/api/predict-batch":
            self._handle_predict_batch()
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def _build_dataset_payload(self):
        import csv

        comparison_rows = []
        cmp_path = BASE_DIR / "data" / "processed" / "feature_value_comparison.csv"
        if cmp_path.is_file():
            with cmp_path.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    comparison_rows.append(row)

        return {
            "source_name": "PhiUSIIL Phishing URL Dataset",
            "raw_rows": 235795,
            "raw_columns": 56,
            "cleaned_rows": 235370,
            "duplicates_removed": 425,
            "feature_count": 21,
            "splits": [
                {"name": "Training (70%)", "rows": 164759, "phishing": 70364, "legitimate": 94395},
                {"name": "Validation (15%)", "rows": 35305, "phishing": 15078, "legitimate": 20227},
                {"name": "Testing (15%)", "rows": 35306, "phishing": 15078, "legitimate": 20228},
            ],
            "feature_comparison": comparison_rows,
            "feature_dictionary": [
                {"name": name, "description": desc}
                for name, desc in FEATURE_DESCRIPTIONS.items()
            ],
        }

    def _normalize_model_choice(self, raw_choice):
        choice = str(raw_choice or "ensemble").strip().lower()
        if choice not in {"ensemble", "random_forest", "xgboost"}:
            return "ensemble"
        return choice

    def _handle_predict(self):
        data = self._read_json_body()
        if data is None:
            return

        url = str(data.get("url", "")).strip()
        model_choice = self._normalize_model_choice(data.get("model"))
        skip_history = bool(data.get("skip_history", False))

        if not url:
            self._send_json({"error": "Please enter a URL to scan."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            rf_model, _ = load_models()
            result = predict_url(url, model_choice=model_choice)
            result["explanation"] = explain_prediction(result["features"], rf_model=rf_model)
            if not skip_history:
                record_scan(result)
            result["history_summary"] = get_recent_scans(limit=15)
            self._send_json(result)
        except ValueError as err:
            self._send_json({"error": str(err)}, HTTPStatus.BAD_REQUEST)
        except Exception as err:
            self._send_json({"error": f"Prediction failed: {err}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_predict_batch(self):
        data = self._read_json_body()
        if data is None:
            return

        raw_urls = data.get("urls", [])
        if not isinstance(raw_urls, list):
            self._send_json({"error": "'urls' must be a list of URL strings."}, HTTPStatus.BAD_REQUEST)
            return

        cleaned_urls = [str(item).strip() for item in raw_urls if str(item).strip()]
        if not cleaned_urls:
            self._send_json({"error": "Provide at least one URL to scan."}, HTTPStatus.BAD_REQUEST)
            return

        if len(cleaned_urls) > 50:
            cleaned_urls = cleaned_urls[:50]

        model_choice = self._normalize_model_choice(data.get("model"))
        load_models()

        results = []
        phishing_count = 0
        legitimate_count = 0
        error_count = 0

        for item_url in cleaned_urls:
            try:
                res = predict_url(item_url, model_choice=model_choice)
                if res["is_phishing"]:
                    phishing_count += 1
                else:
                    legitimate_count += 1
                record_scan(res)
                results.append({
                    "url": res["url"],
                    "status": "ok",
                    "verdict": res["verdict"],
                    "is_phishing": res["is_phishing"],
                    "risk_score": res["risk_score"],
                    "risk_level": res["risk_level"],
                    "rf_prob": res["models"]["random_forest"]["phishing_probability"],
                    "xgb_prob": res["models"]["xgboost"]["phishing_probability"],
                })
            except Exception as err:
                error_count += 1
                results.append({
                    "url": item_url,
                    "status": "error",
                    "error": str(err),
                })

        self._send_json({
            "active_model": model_choice,
            "summary": {
                "total": len(results),
                "phishing": phishing_count,
                "legitimate": legitimate_count,
                "errors": error_count,
            },
            "results": results,
            "history_summary": get_recent_scans(limit=15),
        })


class LocalIPv4Server(ThreadingHTTPServer):
    allow_reuse_address = False


class LocalIPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = False


def run_server(host="127.0.0.1", port=8000):
    """Initialize SQLite store, preload ML models, and start localhost HTTP server."""
    print("\n========== PHISHGUARD LOCALHOST DEMO ==========")
    init_db()
    print("Loading trained Random Forest & XGBoost models...")
    load_models()

    servers = [LocalIPv4Server((host, port), PhishGuardHandler)]
    try:
        servers.append(LocalIPv6Server(("::1", port), PhishGuardHandler))
    except OSError:
        pass

    for srv in servers[1:]:
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

    print(f"Server running at: http://localhost:{port} (and http://{host}:{port})")
    print("Press Ctrl+C to stop.\n")
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PhishGuard server...")
        for srv in servers:
            srv.server_close()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    run_server(host="127.0.0.1", port=port)
