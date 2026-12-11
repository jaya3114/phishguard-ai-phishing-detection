
"""
PhishGuard - Original URL Duplicate Investigation

Checks:
1. Duplicate original URLs.
2. Same URL with conflicting labels.
3. Unique URL count.
4. Duplicate URL statistics.

Original dataset remains unchanged.
"""

import pandas as pd
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_urls.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    required = {"URL", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            "Dataset must contain URL and label columns."
        )

    df = df.dropna(subset=["URL", "label"]).copy()

    df["URL"] = df["URL"].astype(str).str.strip()

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(subset=["label"])

    return df


# ==========================================
# 3. BASIC STATISTICS
# ==========================================

def inspect_dataset(df):

    print("\n========== ORIGINAL URL STATISTICS ==========\n")

    print("Total records:", len(df))

    print("Unique original URLs:", df["URL"].nunique())

    print(
        "Exact duplicate URL rows:",
        df.duplicated(subset=["URL"]).sum()
    )

    print("\nLabel distribution:")

    print(df["label"].value_counts().sort_index())


# ==========================================
# 4. DUPLICATE URL AUDIT
# ==========================================

def inspect_duplicates(df):

    print("\n========== DUPLICATE URL AUDIT ==========\n")

    duplicate_mask = df.duplicated(
        subset=["URL"],
        keep=False
    )

    duplicates = df[duplicate_mask].copy()

    print("Rows belonging to duplicate URL groups:",
          len(duplicates))

    print(
        "Unique duplicate URLs:",
        duplicates["URL"].nunique()
    )

    if not duplicates.empty:

        duplicate_groups = (
            duplicates.groupby("URL")
            .agg(
                total_rows=("label", "size"),
                unique_labels=("label", "nunique"),
                labels=("label", lambda x: sorted(set(x)))
            )
            .reset_index()
        )

        print("\nDuplicate URL examples:")

        print(duplicate_groups.head(10).to_string(index=False))

    else:

        duplicate_groups = pd.DataFrame(
            columns=[
                "URL",
                "total_rows",
                "unique_labels",
                "labels"
            ]
        )

    return duplicate_groups


# ==========================================
# 5. CONFLICTING LABEL AUDIT
# ==========================================

def inspect_label_conflicts(df):

    print("\n========== URL LABEL CONFLICT AUDIT ==========\n")

    label_counts = (
        df.groupby("URL")["label"]
        .nunique()
    )

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    conflicts = df[
        df["URL"].isin(conflicting_urls)
    ].sort_values("URL")

    print("URLs with conflicting labels:", len(conflicting_urls))

    if conflicts.empty:

        print("No exact URL label conflicts detected.")

    else:

        print("\nConflicting URL examples:")

        print(conflicts.head(20).to_string(index=False))

    return conflicts


# ==========================================
# 6. SAVE RESULTS
# ==========================================

def save_results(duplicates, conflicts):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    duplicates.to_csv(
        OUTPUT_DIR / "original_url_duplicates.csv",
        index=False
    )

    conflicts.to_csv(
        OUTPUT_DIR / "original_url_label_conflicts.csv",
        index=False
    )

    print("\n========== REPORTS SAVED ==========\n")

    print("original_url_duplicates.csv")

    print("original_url_label_conflicts.csv")


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

def main():

    print("\n========== PHISHGUARD URL INVESTIGATION ==========\n")

    df = load_data()

    inspect_dataset(df)

    duplicates = inspect_duplicates(df)

    conflicts = inspect_label_conflicts(df)

    save_results(
        duplicates,
        conflicts
    )

    print("\n========== INVESTIGATION COMPLETED ==========\n")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nERROR:", error)
