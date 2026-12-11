"""
PhishGuard - Feature-Based Explainability Module

Generates human-readable risk signals and top contributing features
for a scanned URL based on its extracted lexical features and model importances.
"""


FEATURE_DESCRIPTIONS = {
    "url_length": "Total URL character length",
    "domain_length": "Hostname character length",
    "path_length": "URL path character length",
    "query_length": "Query string length",
    "num_dots": "Number of dots in hostname",
    "num_hyphens": "Number of hyphens in hostname",
    "num_subdomains": "Subdomain depth",
    "num_digits": "Digits in URL",
    "num_special_chars": "Special characters in URL",
    "has_https": "Uses HTTPS encryption",
    "uses_ip_address": "Uses raw IP address instead of domain",
    "suspicious_keyword_count": "Suspicious keywords detected",
    "has_suspicious_keywords": "Contains phishing-related keywords",
    "url_entropy": "Shannon entropy of URL characters",
    "is_shortened_url": "Uses URL shortening service",
    "has_at_symbol": "Contains '@' redirect symbol",
    "has_double_slash_in_path": "Contains '//' in URL path",
    "has_punycode": "Contains IDN punycode ('xn--')",
    "has_hyphen_in_domain": "Contains hyphen in domain",
    "has_port": "Specifies an explicit port",
    "suspicious_pattern_count": "Suspicious path/query patterns",
}


def explain_prediction(features, rf_model=None):
    """Build clear risk/safety signals and top feature importances."""
    signals = []

    if features.get("uses_ip_address"):
        signals.append({
            "severity": "high",
            "title": "Raw IP address hostname",
            "detail": "Legitimate services rarely serve public login pages from bare IP addresses.",
        })

    if not features.get("has_https"):
        signals.append({
            "severity": "high",
            "title": "No HTTPS scheme",
            "detail": "URL does not use HTTPS encryption (`has_https = 0`).",
        })
    else:
        signals.append({
            "severity": "safe",
            "title": "HTTPS scheme present",
            "detail": "URL uses HTTPS (`has_https = 1`). Note: phishing sites can still obtain TLS certificates.",
        })

    kw_count = features.get("suspicious_keyword_count", 0)
    if kw_count > 0:
        signals.append({
            "severity": "high" if kw_count >= 2 else "medium",
            "title": f"{kw_count} suspicious keyword(s) found",
            "detail": "Contains credential/urgency terms (e.g., login, verify, update, secure, account).",
        })

    if features.get("has_at_symbol"):
        signals.append({
            "severity": "high",
            "title": "'@' symbol in URL",
            "detail": "The '@' symbol can obscure the true destination host in URLs.",
        })

    if features.get("has_punycode"):
        signals.append({
            "severity": "high",
            "title": "Punycode domain ('xn--')",
            "detail": "Internationalized domain encoding may indicate a lookalike homograph attack.",
        })

    if features.get("is_shortened_url"):
        signals.append({
            "severity": "medium",
            "title": "URL shortener detected",
            "detail": "Shortened links hide the final destination domain.",
        })

    if features.get("has_double_slash_in_path"):
        signals.append({
            "severity": "medium",
            "title": "Double slash '//' in path",
            "detail": "Unexpected '//' in the URL path is a common open-redirect/obfuscation pattern.",
        })

    if features.get("suspicious_pattern_count", 0) > 0:
        signals.append({
            "severity": "medium",
            "title": f"{features['suspicious_pattern_count']} suspicious pattern(s)",
            "detail": "Detected encoded sequences, executable extensions, or credential-action combinations.",
        })

    if features.get("num_subdomains", 0) >= 3:
        signals.append({
            "severity": "medium",
            "title": f"Deep subdomain nesting ({features['num_subdomains']} subdomains)",
            "detail": "Excessive subdomains are frequently used to mimic trusted brands.",
        })

    if features.get("has_hyphen_in_domain"):
        signals.append({
            "severity": "medium" if features.get("num_hyphens", 0) >= 2 else "info",
            "title": f"Hyphen(s) in domain ({features.get('num_hyphens', 0)})",
            "detail": "Hyphenated domains are often used in brand-impersonation URLs.",
        })

    if features.get("url_length", 0) >= 75:
        signals.append({
            "severity": "medium",
            "title": f"Long URL ({features['url_length']} chars)",
            "detail": "Unusually long URLs often hide misleading parameters or subdomains.",
        })

    if features.get("has_port"):
        signals.append({
            "severity": "medium",
            "title": "Non-standard or explicit port",
            "detail": "Explicit port numbers in URLs are uncommon for legitimate consumer websites.",
        })

    top_importances = []
    if rf_model is not None and hasattr(rf_model, "feature_importances_"):
        pairs = sorted(
            zip(rf_model.feature_names_in_, rf_model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )[:6]
        for name, imp in pairs:
            top_importances.append({
                "feature": name,
                "label": FEATURE_DESCRIPTIONS.get(name, name),
                "importance": round(float(imp) * 100, 2),
                "value": features.get(name),
            })

    return {
        "signals": signals,
        "top_features": top_importances,
    }
