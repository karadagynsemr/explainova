"""Exercise the zero-placeholder policy with small, synthetic inputs."""
import unittest

import pandas as pd
from docx import Document

from src.preprocessing import preprocess_data, replace_zero_values_with_missing
from src.utils import generate_word_report


class ZeroHandlingTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "retries": [0, 3, 2, 4, 1],
            "duration": [0, 10, 20, 21, 30],
            "result": [0, 1, 1, 0, 1],
        })

    def test_zero_is_valid_by_default(self):
        features, _, report, _ = preprocess_data(self.data, "result")
        self.assertEqual(features.loc[0, "duration"], 0)
        self.assertEqual(report["zero_as_missing_counts"], {})
        self.assertEqual(report["zero_missing_values_replaced"], 0)

    def test_replace_only_selected_features_without_changing_input(self):
        original = self.data.copy()
        cleaned, counts = replace_zero_values_with_missing(
            self.data, ["duration", "result", "absent"], target_column="result"
        )
        self.assertEqual(counts, {"duration": 1})
        self.assertTrue(pd.isna(cleaned.loc[0, "duration"]))
        pd.testing.assert_frame_equal(cleaned[["retries", "result"]], original[["retries", "result"]])
        pd.testing.assert_frame_equal(self.data, original)

    def test_string_zeros_exclude_existing_missing_and_non_numeric_values(self):
        frame = pd.DataFrame({"x": ["0", "0.0", None, "text", "1"]})
        cleaned, counts = replace_zero_values_with_missing(frame, ["x"])
        self.assertEqual(counts, {"x": 2})
        self.assertEqual(cleaned["x"].isna().tolist(), [True, True, True, False, False])
        self.assertEqual(cleaned["x"].iloc[3:].tolist(), ["text", "1"])

    def test_fractional_median_for_nullable_integers(self):
        for dtype in ("Int64", "UInt32"):
            with self.subTest(dtype=dtype):
                frame = self.data.astype({"duration": dtype})
                features, target, report, _ = preprocess_data(
                    frame, "result", zero_as_missing_columns=["duration"],
                    apply_feature_reduction=True,
                )
                self.assertEqual(features.loc[0, "duration"], (20 + 21) / 2)
                self.assertEqual(features.loc[0, "retries"], 0)
                pd.testing.assert_series_equal(target, frame["result"])
                self.assertEqual(report["filled_missing_numerical"], ["duration"])
                self.assertEqual(report["zero_as_missing_counts"], {"duration": 1})

    def test_word_report_uses_the_preprocessing_counts(self):
        self.data.loc[1, "duration"] = 0
        _, _, report, _ = preprocess_data(
            self.data, "result", zero_as_missing_columns=["duration", "retries"]
        )
        self.assertEqual(report["zero_as_missing_counts"], {"duration": 2, "retries": 1})
        self.assertEqual(report["zero_missing_values_replaced"], 3)
        output = generate_word_report("result", report, pd.DataFrame(), "classification")
        paragraphs = [p.text for p in Document(output).paragraphs]
        self.assertTrue(any("Converted 3 zero placeholder" in p and "2 selected column" in p
                            for p in paragraphs))
