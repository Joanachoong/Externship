"""Verify conservative multi-label decisions without loading model weights."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/Youtube"))
from analyze_youtube import ACTIVE_KEYWORDS, THEME_DESCRIPTIONS, keyword_evidence, select_themes, theme_keywords


class YoutubeAnalysisTests(unittest.TestCase):
    def test_same_expanded_glassdoor_vocabulary(self):
        self.assertEqual(set(THEME_DESCRIPTIONS), set(theme_keywords))
        self.assertEqual(len(set(THEME_DESCRIPTIONS.values())), len(theme_keywords))

    def test_multiple_supported_themes_and_no_forced_theme(self):
        pay, schedule, safety = "Compensation & Benefits", "Scheduling Issues", "Safety & Injury Reporting"
        scores = {pay: 0.9, schedule: 0.8, safety: 0.4}
        evidence = {pay: {"keywords": ["pay"]}, schedule: {"keywords": ["shift"]},
                    safety: {"keywords": ["safety training"]}}
        self.assertEqual(select_themes(scores, evidence), [pay, schedule])
        self.assertEqual(select_themes(scores, {}), [])
        self.assertEqual(select_themes({pay: 0.49}, evidence), [])
        self.assertEqual(select_themes({pay: 0.5}, evidence), [pay])
        evidence[pay]["specific_keywords"] = ["pay"]
        self.assertEqual(select_themes({pay: 0.1}, evidence), [pay])

    def test_keyword_boundaries_and_empty_normalized_phrases(self):
        evidence = keyword_evidence([
            "Corporate strategy attempts something entirely unrelated.",
            "I was here. Subscribe to this channel.",
            "The manager discussed wages and night shifts.",
        ])
        self.assertNotIn("Surveillance-Driven Micromanagement", evidence[0])
        self.assertNotIn("Operational Inflexibility & Burnout", evidence[0])
        self.assertNotIn("Temporary vs. Long-Term Career", evidence[0])
        self.assertNotIn("Emotional Tone & Voice", evidence[1])
        self.assertIn("Management Support & Communication", evidence[2])
        self.assertIn("Compensation & Benefits", evidence[2])
        self.assertIn("Scheduling Issues", evidence[2])
        for matches in evidence[2].values():
            self.assertTrue(matches["keywords"])
            self.assertEqual(matches["excerpts"], ["The manager discussed wages and night shifts."])

    def test_preserves_phrase_negation_and_avoids_stem_collisions(self):
        evidence = keyword_evidence([
            "The process assistant position is my favorite position.",
            "My career involved training on machinery; reports were published.",
            "The medical emergency required CPR and a hospital.",
            "Evening hours were predicted in the tornado warning.",
        ])
        self.assertNotIn("Workplace Politics, Favoritism & Bias", evidence[0])
        self.assertNotIn("positive", evidence[0].get("Praise & Positive Signals", {}).get("keywords", []))
        self.assertNotIn("no career", evidence[1].get("Temporary vs. Long-Term Career", {}).get("keywords", []))
        self.assertNotIn("no training", evidence[1].get("Training Gaps", {}).get("keywords", []))
        self.assertNotIn("Compensation & Benefits", evidence[2])
        self.assertNotIn("Scheduling Issues", evidence[3])

    def test_praise_requires_an_employment_target(self):
        theme = "Praise & Positive Signals"
        texts = [
            "At my Amazon job I recommend these boots.",
            "I recommend these shoes for my Amazon job.",
            "I recommend energy drinks for an Amazon shift.",
            "Amazon workers should subscribe to this channel.",
            "I recommend this job.",
            "I recommend working at Amazon.",
            "I am satisfied with the benefits.",
            "I enjoyed working here.",
            "I would not recommend this job.",
        ]
        evidence = keyword_evidence(texts)
        for matches in evidence[:4] + evidence[-1:]:
            self.assertNotIn(theme, matches)
        for matches in evidence[4:8]:
            self.assertIn(theme, matches)
        self.assertFalse({"boots", "shoes", "drinks", "subscribe", "channel"} & set(ACTIVE_KEYWORDS[theme]))

    def test_bathroom_cleanliness_is_physical_conditions(self):
        theme = "Bathroom Access & Break Restrictions"
        evidence = keyword_evidence([
            "The bathroom is dirty.",
            "There is a dirty restroom at work.",
            "I am holding it in my hands.",
            "The manager denied bathroom access.",
            "I had to hold your bladder until the next break.",
        ])
        for matches in evidence[:3]:
            self.assertNotIn(theme, matches)
        for matches in evidence[:2]:
            self.assertIn("Work Conditions (Physical)", matches)
        for matches in evidence[3:]:
            self.assertIn(theme, matches)
        self.assertNotIn("dirty bathroom", ACTIVE_KEYWORDS[theme])
        self.assertNotIn("dirty restroom", ACTIVE_KEYWORDS[theme])

    def test_full_management_and_supervision_forms_match(self):
        theme = "Management Support & Communication"
        forms = ["manager", "managers", "management", "manage", "managed", "managing",
                 "supervisor", "supervisors", "supervision", "supervise", "supervised", "supervising", "supervisory"]
        for form, matches in zip(forms, keyword_evidence([f"The {form} at work provided no support." for form in forms])):
            with self.subTest(form=form):
                self.assertIn(theme, matches)
                self.assertTrue(matches[theme]["specific_keywords"])


if __name__ == "__main__":
    unittest.main()
