from __future__ import annotations

import json
import site
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / "vendor"))
site.addsitedir(str(ROOT / "src"))

from raw_text_review_pipeline.data import parse_debojit_csv, parse_difraud_split


class DataLoadingTests(unittest.TestCase):
    def test_parse_difraud_split_maps_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "train.jsonl"
            rows = [
                {"text": "real review", "label": 0},
                {"text": "fake review", "label": 1},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

            samples = parse_difraud_split(path, "train")

            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0].label_name, "non-deceptive")
            self.assertEqual(samples[1].label_name, "deceptive")

    def test_parse_debojit_csv_samples_balanced_subset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fake_reviews.csv"
            path.write_text(
                "category,rating,label,text_\n"
                "home,5.0,CG,synthetic review one\n"
                "home,4.0,CG,synthetic review two\n"
                "home,5.0,OR,organic review one\n"
                "home,3.0,OR,organic review two\n",
                encoding="utf-8",
            )

            samples = parse_debojit_csv(path, max_per_label=1, random_state=7)

            self.assertEqual(len(samples), 2)
            self.assertEqual(sorted(sample.label for sample in samples), [0, 1])


if __name__ == "__main__":
    unittest.main()
