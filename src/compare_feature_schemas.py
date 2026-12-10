
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"

EXTRACTED_PATH = (
    BASE_DIR / "data/processed/feature_extracted_urls.csv"
)

print("\n========== PHISHGUARD FEATURE COMPARISON ==========\n")

# Read only column headers first
raw_columns = pd.read_csv(RAW_PATH, nrows=0).columns.tolist()

extracted_columns = pd.read_csv(
    EXTRACTED_PATH,
    nrows=0
).columns.tolist()

# Exclude identifiers and target
excluded = {"URL", "FILENAME", "label"}

raw_features = [
    col for col in raw_columns
    if col not in excluded
]

extracted_features = [
    col for col in extracted_columns
    if col not in excluded
]

# Exact matching column names
common = sorted(
    set(raw_features) & set(extracted_features)
)

raw_only = sorted(
    set(raw_features) - set(extracted_features)
)

extracted_only = sorted(
    set(extracted_features) - set(raw_features)
)

print("RAW DATASET FEATURES:", len(raw_features))

print("PHISHGUARD FEATURES:", len(extracted_features))

print("\n========== COMMON FEATURES ==========\n")

for col in common:
    print(col)

print("\n========== RAW DATASET ONLY ==========\n")

for col in raw_only:
    print(col)

print("\n========== PHISHGUARD ONLY ==========\n")

for col in extracted_only:
    print(col)

print("\n========== COMPARISON SUMMARY ==========\n")

print("Common:", len(common))
print("Raw only:", len(raw_only))
print("PhishGuard only:", len(extracted_only))

# Save complete feature comparison report

report_lines = []

report_lines.append("========== RAW DATASET ONLY ==========")
report_lines.extend(raw_only)

report_lines.append("")
report_lines.append("========== PHISHGUARD ONLY ==========")
report_lines.extend(extracted_only)

report_lines.append("")
report_lines.append("========== COMMON FEATURES ==========")
report_lines.extend(common)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "feature_mapping_input.txt"
)

OUTPUT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\nFeature lists saved successfully!")
print("Location:", OUTPUT_PATH)

print("\n========== COMPARISON COMPLETED ==========\n")
