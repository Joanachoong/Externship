import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from text_engine.human_evaluation import fill_missing_themes


class ManualThemeFallbackTests(unittest.TestCase):
    def setUp(self):
        self.predictions = pd.DataFrame([
            {"review_id": 27, "column": "review_pros", "text": "Easy work", "zero_shot_labels": [],
             "bertopic_labels": [0], "bertopic_theme_labels": ["work_pace"]},
            {"review_id": 45, "column": "review_cons", "text": "Coworker issues", "zero_shot_labels": [],
             "bertopic_labels": [], "bertopic_theme_labels": []},
            {"review_id": 56, "column": "summary", "text": "Meh", "zero_shot_labels": ["work_pace"],
             "bertopic_labels": [2], "bertopic_theme_labels": []},
            {"review_id": 97, "column": "review_cons", "text": "Pay", "zero_shot_labels": [],
             "bertopic_labels": [], "bertopic_theme_labels": []},
        ])
        self.themes = ["work_pace", "culture_people"]

    def test_only_empty_assignments_receive_review_fallbacks(self):
        original = self.predictions.copy(deep=True)
        result = fill_missing_themes(self.predictions, theme_names=self.themes,
                                     review_labels={27: {"themes": ["culture_people"]},
                                                    45: {"themes": ["culture_people"]}})
        rows = result["predictions_with_manual"].set_index("review_id")
        self.assertEqual(rows.loc[27, "zero_shot_labels_with_manual"], ["culture_people"])
        self.assertEqual(rows.loc[27, "bertopic_themes_with_manual"], ["work_pace"])
        self.assertEqual(rows.loc[27, "bertopic_label_source"], "model")
        self.assertEqual(rows.loc[45, "bertopic_labels"], [])
        self.assertEqual(rows.loc[45, "bertopic_themes_with_manual"], ["culture_people"])
        self.assertTrue(rows.loc[45, "needs_field_confirmation"])
        pd.testing.assert_frame_equal(self.predictions, original)

    def test_field_labels_take_priority_and_reviewed_empty_set_is_valid(self):
        result = fill_missing_themes(self.predictions, theme_names=self.themes,
                                     review_labels={45: {"themes": ["work_pace"]}},
                                     field_labels={45: {"review_cons": {"themes": []}}})
        row = result["predictions_with_manual"].set_index("review_id").loc[45]
        self.assertEqual(row.bertopic_themes_with_manual, [])
        self.assertEqual(row.bertopic_label_source, "manual_field")
        self.assertFalse(row.requires_new_manual_label)
        self.assertFalse(row.needs_field_confirmation)

    def test_unmapped_topic_is_distinct_from_no_topic(self):
        result = fill_missing_themes(self.predictions, theme_names=self.themes)
        rows = result["predictions_with_manual"].set_index("review_id")
        self.assertTrue(rows.loc[56, "bertopic_mapping_gap"])
        self.assertFalse(rows.loc[56, "bertopic_no_discovered_topic"])
        self.assertTrue(rows.loc[45, "bertopic_no_discovered_topic"])
        self.assertEqual(len(result["manual_label_queue"]), 4)

    def test_unknown_review_and_theme_are_rejected(self):
        for labels in [{999: {"themes": []}}, {27: {"themes": ["unknown"]}}, {27: {"themes": "work_pace"}}]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                fill_missing_themes(self.predictions, theme_names=self.themes, review_labels=labels)

    def test_empty_prediction_set_has_no_manual_work(self):
        result = fill_missing_themes(self.predictions.iloc[:0], theme_names=self.themes)
        self.assertTrue(result["manual_label_queue"].empty)
        self.assertTrue(result["field_confirmation_queue"].empty)


if __name__ == "__main__":
    unittest.main()
