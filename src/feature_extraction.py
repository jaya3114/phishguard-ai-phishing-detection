
"""
PhishGuard - Complete URL Feature Extraction Module
"""

import re
import math
import ipaddress

from collections import Counter
from urllib.parse import urlsplit
from pathlib import Path

import pandas as pd


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_urls.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_extracted_urls.csv"
)


# ==========================================
# SUSPICIOUS KEYWORDS
# ==========================================

SUSPICIOUS_KEYWORDS = {
    "login", "signin", "verify", "verification",
    "update", "secure", "account", "password",
    "banking", "confirm", "wallet", "credential",
    "recover", "authenticate", "payment"
}


# ==========================================
# URL SHORTENING SERVICES
# ==========================================

SHORTENING_SERVICES = {
    "bit.ly", "tinyurl.com", "t.co",
    "goo.gl", "is.gd", "buff.ly",
    "ow.ly", "shorturl.at", "cutt.ly"
}


# ==========================================
# 1. ENTROPY CALCULATION
# ==========================================

def calculate_entropy(text):

    if not text:
        return 0.0

    frequency = Counter(text)
    length = len(text)

    entropy = 0.0

    for count in frequency.values():

        probability = count / length

        entropy -= probability * math.log2(probability)

    return round(entropy, 4)


# ==========================================
# 2. URL PARSING
# ==========================================

def parse_url(url):

    url = str(url).strip()

    if not url:
        raise ValueError("URL cannot be empty.")

    if any(character.isspace() for character in url):
        raise ValueError("URL contains whitespace.")

    has_scheme = bool(
        re.match(
            r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
            url
        )
    )

    parse_target = url if has_scheme else "//" + url

    parsed = urlsplit(parse_target)

    hostname = parsed.hostname or ""

    if not hostname:
        raise ValueError("Invalid URL hostname.")

    return url, parsed, hostname.lower()


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def extract_url_features(url):

    original_url, parsed, hostname = parse_url(url)

    hostname = hostname.rstrip(".")

    try:
        ascii_hostname = hostname.encode(
            "idna"
        ).decode("ascii")

    except UnicodeError:
        ascii_hostname = hostname

    path = parsed.path or ""
    query = parsed.query or ""

    # Domain features
    domain_length = len(hostname)

    labels = [
        part for part in hostname.split(".") if part
    ]

    num_subdomains = max(0, len(labels) - 2)

    # IP address detection
    try:
        ipaddress.ip_address(hostname)
        uses_ip_address = 1

    except ValueError:
        uses_ip_address = 0

    # HTTPS detection
    has_https = int(parsed.scheme.lower() == "https")

    # Suspicious keywords
    url_lower = original_url.lower()

    found_keywords = [
        keyword
        for keyword in SUSPICIOUS_KEYWORDS
        if re.search(
            r"(?<![a-z0-9])"
            + re.escape(keyword)
            + r"(?![a-z0-9])",
            url_lower
        )
    ]

    suspicious_keyword_count = len(found_keywords)

    # URL shortening detection
    is_shortened_url = int(
        hostname in SHORTENING_SERVICES
        or any(
            hostname.endswith("." + service)
            for service in SHORTENING_SERVICES
        )
    )

    # Special characters
    special_characters = re.findall(
        r"[^a-zA-Z0-9]",
        original_url
    )

    # Suspicious patterns
    pattern_text = path + "?" + query

    suspicious_patterns = [
        r"//",
        r"%[0-9a-fA-F]{2}",
        r"\.(exe|zip|scr|bat|cmd)(?:$|[?#])",
        r"(?:login|verify|update)[-_]?(?:account|user|secure)"
    ]

    suspicious_pattern_count = (
        int("@" in original_url)
        + sum(
            bool(re.search(pattern, pattern_text))
            for pattern in suspicious_patterns
        )
    )

    # Numeric characters
    num_digits = sum(
        character.isdigit()
        for character in original_url
    )

    # Final numerical features
    features = {

        "url_length": len(original_url),

        "domain_length": domain_length,

        "path_length": len(path),

        "query_length": len(query),

        "num_dots": hostname.count("."),

        "num_hyphens": hostname.count("-"),

        "num_subdomains": num_subdomains,

        "num_digits": num_digits,

        "num_special_chars": len(special_characters),

        "has_https": has_https,

        "uses_ip_address": uses_ip_address,

        "suspicious_keyword_count": suspicious_keyword_count,

        "has_suspicious_keywords": int(
            suspicious_keyword_count > 0
        ),

        "url_entropy": calculate_entropy(original_url),

        "is_shortened_url": is_shortened_url,

        "has_at_symbol": int("@" in original_url),

        "has_double_slash_in_path": int("//" in path),

        "has_punycode": int("xn--" in ascii_hostname),

        "has_hyphen_in_domain": int("-" in hostname),

        "has_port": int(parsed.port is not None),

        "suspicious_pattern_count": suspicious_pattern_count

    }

    return features


# ==========================================
# 4. BATCH FEATURE EXTRACTION
# ==========================================

def extract_dataset_features():

    print("\n========== PHISHGUARD FEATURE EXTRACTION ==========\n")

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print("Dataset loaded successfully!")
    print("Total URLs:", len(df))

    if not {"URL", "label"}.issubset(df.columns):

        raise ValueError(
            "Dataset must contain URL and label columns."
        )

    feature_records = []
    valid_indices = []
    invalid_count = 0

    urls = df["URL"].tolist()

    for index, url in enumerate(urls):

        try:

            features = extract_url_features(url)

            feature_records.append(features)
            valid_indices.append(index)

        except (ValueError, TypeError, UnicodeError):

            invalid_count += 1

        if (index + 1) % 25000 == 0:

            print(
                f"Processed {index + 1:,} / {len(urls):,} URLs"
            )

    if not feature_records:

        raise ValueError("No valid URLs were processed.")

    features_df = pd.DataFrame(feature_records)

    valid_data = (
        df.iloc[valid_indices][["URL", "label"]]
        .reset_index(drop=True)
    )

    final_df = pd.concat(
        [valid_data, features_df],
        axis=1
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== EXTRACTION REPORT ==========\n")

    print("Total input URLs:", len(df))

    print("Successfully processed:", len(final_df))

    print("Invalid URLs skipped:", invalid_count)

    print(
        "Total numerical features:",
        len(features_df.columns)
    )

    print("\nFeature names:\n")

    print(features_df.columns.tolist())

    print("\nFirst 5 records:\n")

    print(final_df.head().to_string())

    print("\n========== DATASET SAVED ==========\n")

    print("Saved location:", OUTPUT_PATH)

    print("\nFeature extraction completed successfully!")


# ==========================================
# 5. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    try:

        extract_dataset_features()

    except Exception as error:

        print("\nERROR:", error)
