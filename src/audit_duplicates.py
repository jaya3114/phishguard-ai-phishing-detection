
"""
PhishGuard - Detailed Duplicate and Label Conflict Audit

Checks:
1. Duplicate feature vectors within each split.
2. Conflicting labels for identical feature vectors.
3. Feature-vector overlap between splits.
4. Cross-split label conflicts.

This program does NOT modify any dataset.
"""

import pandas as pd
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

FILES = {
    "Training": SPLIT_DIR / "train.csv",
    "Validation": SPLIT_DIR / "validation.csv",
    "Testing": SPLIT_DIR / "test.csv"
}


# ==========================================
# 2. LOAD DATASETS
# ==========================================

def load_datasets():

    datasets = {}

    for name, path in FILES.items():

        if not path.exists():
            raise FileNotFoundError(path)

        datasets[name] = pd.read_csv(path)

    return datasets


# ==========================================
# 3. WITHIN-SPLIT DUPLICATE AUDIT
# ==========================================

def inspect_within_split(datasets, features):

    print("\n========== WITHIN-SPLIT AUDIT ==========\n")

    for name, df in datasets.items():

        duplicate_vectors = df.duplicated(
            subset=features,
            keep=False
        )

        conflicting = (
            df.groupby(features, dropna=False)["label"]
            .nunique()
        )

        conflict_groups = conflicting[conflicting > 1]

        print(f"\n{name}")

        print("Total rows:", len(df))

        print(
            "Repeated feature-vector rows:",
            int(duplicate_vectors.sum())
        )

        print(
            "Feature vectors with conflicting labels:",
            len(conflict_groups)
        )


# ==========================================
# 4. CROSS-SPLIT AUDIT
# ==========================================

def inspect_cross_split(datasets, features):

    print("\n========== CROSS-SPLIT AUDIT ==========\n")

    combined = pd.concat(
        [
            df.assign(split=name)
            for name, df in datasets.items()
        ],
        ignore_index=True
    )

    grouped = combined.groupby(
        features,
        dropna=False
    ).agg(
        split_count=("split", "nunique"),
        label_count=("label", "nunique"),
        total_rows=("label", "size"),
        splits=("split", lambda x: ", ".join(sorted(set(x))))
    ).reset_index()

    # Feature vectors appearing in multiple splits
    overlaps = grouped[
        grouped["split_count"] > 1
    ]

    # Same feature vector but different labels
    conflicts = grouped[
        (grouped["split_count"] > 1) &
        (grouped["label_count"] > 1)
    ]

    print(
        "Shared feature-vector groups:",
        len(overlaps)
    )

    print(
        "Cross-split conflicting-label groups:",
        len(conflicts)
    )

    if not conflicts.empty:

        print("\nConflicting examples:")

        print(
            conflicts[
                features + [
                    "split_count",
                    "label_count",
                    "splits"
                ]
            ].head(10).to_string(index=False)
        )

    return overlaps, conflicts


# ==========================================
# 5. SAVE DETAILED AUDIT
# ==========================================

def save_audit(overlaps, conflicts):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    overlaps.to_csv(
        OUTPUT_DIR / "cross_split_overlaps.csv",
        index=False
    )

    conflicts.to_csv(
        OUTPUT_DIR / "label_conflicts.csv",
        index=False
    )

    print("\nAudit files saved:")

    print("cross_split_overlaps.csv")

    print("label_conflicts.csv")


# ==========================================
# 6. MAIN
# ==========================================

def main():

    print("\n========== PHISHGUARD DUPLICATE AUDIT ==========\n")

    datasets = load_datasets()

    features = [
        col for col in datasets["Training"].columns
        if col != "label"
    ]

    for name, df in datasets.items():

        if set(df.columns) != set(datasets["Training"].columns):
            raise ValueError(
                f"Column mismatch in {name}"
            )

    inspect_within_split(
        datasets,
        features
    )

    overlaps, conflicts = inspect_cross_split(
        datasets,
        features
    )

    save_audit(
        overlaps,
        conflicts
    )

    print("\n========== DUPLICATE AUDIT COMPLETED ==========\n")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nERROR:", error)
