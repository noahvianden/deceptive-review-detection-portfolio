from __future__ import annotations

import site
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / "vendor"))
site.addsitedir(str(ROOT / "src"))

from raw_text_review_pipeline.config import load_experiment_config
from raw_text_review_pipeline.data import RawReviewSample
from raw_text_review_pipeline.features import StylometricFeatures
from raw_text_review_pipeline.nlp import normalize_text, prepare_samples


class NlpFeatureTests(unittest.TestCase):
    def test_normalize_text_collapses_whitespace(self) -> None:
        self.assertEqual(normalize_text("A   test\n\nvalue"), "A test value")

    def test_prepare_samples_and_style_features(self) -> None:
        config = load_experiment_config(ROOT)
        samples = (
            RawReviewSample(
                sample_id="sample-1",
                source_dataset="unit",
                split="test",
                label=1,
                label_name="deceptive",
                text="I absolutely love this lamp! It looks amazing and works perfectly.",
                group="home",
                metadata=(),
            ),
        )

        prepared = prepare_samples(samples, config)
        feature_matrix = StylometricFeatures().fit_transform(prepared)

        self.assertEqual(len(prepared), 1)
        self.assertGreater(feature_matrix[0][0], 0.0)
        self.assertGreater(feature_matrix[0][1], 0.0)


if __name__ == "__main__":
    unittest.main()
