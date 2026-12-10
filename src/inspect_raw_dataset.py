import sys

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from pathlib import Path

# Project path
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

print("\n========== PHISHGUARD RAW DATASET INSPECTION ==========\n")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Dataset size
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

# Display every column
print("\n========== ALL COLUMN NAMES ==========\n")

for number, column in enumerate(df.columns, start=1):

    print(f"{number}. {column}")

# Identify important columns
print("\n========== IMPORTANT COLUMNS ==========\n")

for column in df.columns:

    if any(
        word in column.lower()
        for word in ["url", "label", "phish", "class", "filename"]
    ):

        print(column)

# Display first 3 rows
print("\n========== FIRST 3 ROWS ==========\n")

print(df.head(3).to_string(index=False))

# Missing values
print("\n========== MISSING VALUES ==========\n")

print(df.isnull().sum().to_string())

print("\n========== INSPECTION COMPLETED ==========\n")
