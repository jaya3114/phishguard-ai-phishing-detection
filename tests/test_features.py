import unittest

from src.feature_extraction import extract_url_features


class ExtractUrlFeaturesTests(unittest.TestCase):
    def test_extracts_the_model_feature_schema(self):
        features = extract_url_features("https://example.com/login?user=42")

        self.assertEqual(len(features), 21)
        self.assertEqual(features["has_https"], 1)
        self.assertEqual(features["domain_length"], len("example.com"))
        self.assertEqual(features["suspicious_keyword_count"], 1)
        self.assertEqual(features["num_digits"], 2)

    def test_detects_ip_host_and_missing_https(self):
        features = extract_url_features("http://192.0.2.1/login")

        self.assertEqual(features["uses_ip_address"], 1)
        self.assertEqual(features["has_https"], 0)
        self.assertEqual(features["suspicious_keyword_count"], 1)

    def test_rejects_empty_or_whitespace_urls(self):
        for url in ("", "https://example.com/path with spaces"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    extract_url_features(url)


if __name__ == "__main__":
    unittest.main()