"""Check report denominators and source consistency without loading models."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from text_engine.result_report import (
    FIELD_TITLES, RESULTS_FILENAME, build_glassdoor_report, parse_theme_labels,
)


class ResultReportTests(unittest.TestCase):
    def fixture(self, rows):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "results.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    @staticmethod
    def row(review_id, *, text="example", themes="A; B", sentiment="positive"):
        row = {"review_id": review_id}
        for field in FIELD_TITLES:
            row.update({field: text, f"{field}_themes": themes,
                        f"{field}_sentiment_label": sentiment,
                        f"{field}_sentiment_score": ".9" if text.strip() else ""})
        return row

    def test_theme_parser_preserves_commas_and_counts_a_label_once(self):
        labels = ["Workplace Politics, Favoritism & Bias", "Training Gaps"]
        self.assertEqual(parse_theme_labels("; ".join(labels + labels)), labels)
        self.assertEqual(parse_theme_labels(json.dumps(labels + labels)), labels)
        self.assertEqual(parse_theme_labels("  "), [])

    def test_pies_use_assignments_while_bars_use_nonblank_entries(self):
        rows = [self.row(1, themes="A; B; A"), self.row(2, themes="A"),
                self.row(3, themes=""), self.row(4, text="", themes="", sentiment="EMPTY")]
        report = build_glassdoor_report(self.fixture(rows))
        for field in report["fields"]:
            self.assertEqual((field["available"], field["missing"]), (3, 1))
            self.assertEqual(field["coverage"], {"labeled": 2, "unlabeled": 1, "percent": 66.7})
            self.assertEqual(field["themeAssignments"], 3)
            self.assertEqual(field["sentiment"], {"positive": 3, "neutral": 0, "negative": 0})
            first = field["themes"][0]
            self.assertEqual((first["title"], first["count"], first["percent"], first["assignmentPercent"]),
                             ("A", 2, 66.7, 66.7))
        # Two assigned labels in one entry also distinguish the two denominators.
        report = build_glassdoor_report(self.fixture([self.row(1)]))
        first = report["fields"][0]["themes"][0]
        self.assertEqual((first["percent"], first["assignmentPercent"]), (100.0, 50.0))
        self.assertNotIn('"review_id"', json.dumps(report))
        self.assertNotIn('"text"', json.dumps(report))

    def test_invalid_labels_scores_and_blank_text_results_are_rejected(self):
        for changes in [{"pros_sentiment_label": "unknown"}, {"cons_sentiment_score": "nan"},
                        {"summary_sentiment_score": "1.2"}, {"advice_to_management": ""}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_glassdoor_report(self.fixture([{**self.row(1), **changes}]))

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            build_glassdoor_report(self.fixture([self.row(1), self.row(1)]))

    def test_current_export_matches_revised_csv_and_all_four_fields(self):
        actual = build_glassdoor_report(ROOT / "data/processed" / RESULTS_FILENAME,
                                       raw_path=ROOT / "data/raw/glass_reviews.csv")
        exported = json.loads((ROOT / "web/data/analysis.json").read_text())
        self.assertEqual(actual, exported)
        self.assertEqual(len(actual["themes"]), 17)
        self.assertEqual([field["themeAssignments"] for field in actual["fields"]], [204, 188, 29, 15])
        self.assertEqual([field["coverage"]["labeled"] for field in actual["fields"]], [124, 125, 24, 11])
        self.assertEqual([field["sentiment"] for field in actual["fields"]], [
            {"positive": 81, "neutral": 38, "negative": 8},
            {"positive": 5, "neutral": 35, "negative": 87},
            {"positive": 49, "neutral": 50, "negative": 27},
            {"positive": 12, "neutral": 12, "negative": 13},
        ])


if __name__ == "__main__":
    unittest.main()
