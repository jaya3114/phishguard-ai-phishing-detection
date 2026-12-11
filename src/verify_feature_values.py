
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = (
    BASE_DIR / "data" / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

FEATURE_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_extracted_urls.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_value_comparison.csv"
)

FEATURE_PAIRS = {
    "URLLength": "url_length",
    "DomainLength": "domain_length",
    "IsDomainIP": "uses_ip_address",
    "IsHTTPS": "has_https",
    "NoOfSubDomain": "num_subdomains",
    "NoOfDegitsInURL": "num_digits"
}

def main():
    print("\n========== PHISHGUARD VALUE VERIFICATION ==========\n")

    raw = pd.read_csv(RAW_PATH)
    extracted = pd.read_csv(FEATURE_PATH)

    print("Original dataset rows:", len(raw))
    print("Extracted dataset rows:", len(extracted))

    required_raw = ["URL", "label"] + list(FEATURE_PAIRS.keys())

    required_extracted = (
        ["URL", "label"] + list(FEATURE_PAIRS.values())
    )

    missing_raw = set(required_raw) - set(raw.columns)

    missing_extracted = (
        set(required_extracted) - set(extracted.columns)
    )

    if missing_raw or missing_extracted:
        raise ValueError(
            f"Missing raw columns: {missing_raw}\n"
            f"Missing extracted columns: {missing_extracted}"
        )

    raw_conflicts = (
        raw.groupby("URL")["label"].nunique() > 1
    ).sum()

    extracted_conflicts = (
        extracted.groupby("URL")["label"].nunique() > 1
    ).sum()

    print("\nRaw duplicate URLs:", raw["URL"].duplicated().sum())

    print(
        "Extracted duplicate URLs:",
        extracted["URL"].duplicated().sum()
    )

    print("Raw URL label conflicts:", raw_conflicts)

    print("Extracted URL label conflicts:", extracted_conflicts)

    raw_unique = raw.drop_duplicates(
        subset="URL",
        keep="first"
    ).copy()

    extracted_unique = extracted.drop_duplicates(
        subset="URL",
        keep="first"
    ).copy()

    merged = raw_unique.merge(
        extracted_unique,
        on="URL",
        how="inner",
        suffixes=("_raw", "_pg"),
        validate="one_to_one"
    )

    print("\nMatching URLs:", len(merged))

    print(
        "Unmatched raw URLs:",
        len(raw_unique) - len(merged)
    )

    print(
        "Unmatched extracted URLs:",
        len(extracted_unique) - len(merged)
    )

    results = []

    for raw_feature, pg_feature in FEATURE_PAIRS.items():

        raw_values = pd.to_numeric(
            merged[raw_feature],
            errors="coerce"
        )

        pg_values = pd.to_numeric(
            merged[pg_feature],
            errors="coerce"
        )

        valid = raw_values.notna() & pg_values.notna()

        equal = (
            (raw_values[valid] - pg_values[valid]).abs()
            < 1e-9
        )

        matched = int(equal.sum())
        compared = int(valid.sum())

        match_percentage = (
            matched / compared * 100
            if compared else 0
        )

        results.append({
            "Original Feature": raw_feature,
            "PhishGuard Feature": pg_feature,
            "Compared Rows": compared,
            "Matching Values": matched,
            "Mismatching Values": compared - matched,
            "Match Percentage": round(match_percentage, 2)
        })

        print(f"\n{raw_feature} <-> {pg_feature}")

        print("Compared:", compared)
        print("Matching:", matched)
        print("Mismatching:", compared - matched)

        print(
            "Match percentage:",
            round(match_percentage, 2),
            "%"
        )

    label_match = (
        merged["label_raw"].astype(str)
        == merged["label_pg"].astype(str)
    )

    print("\n========== LABEL VERIFICATION ==========")

    print("Matching labels:", int(label_match.sum()))

    print("Mismatching labels:", int((~label_match).sum()))

    report = pd.DataFrame(results)

    report.to_csv(OUTPUT_PATH, index=False)

    print("\n========== VERIFICATION COMPLETED ==========")

    print("\nComparison report saved:")

    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
