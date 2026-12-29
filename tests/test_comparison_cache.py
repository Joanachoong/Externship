"""Exercise cache correctness without downloading weights or fitting models."""

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from text_engine.comparison_cache import (
    ComparisonCacheError, cached_compare_theme_models, load_theme_comparison,
    save_theme_comparison,
)
from text_engine.model_comparison import (
    EMBEDDING_MODEL, ZERO_SHOT_MODEL, TEXT_COLUMNS, apply_topic_mapping,
    prepare_documents,
)
from text_engine.theme_config import THEME_DESCRIPTIONS


class ComparisonCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cache = Path(self.temporary.name)
        self.df = pd.DataFrame([
            {"review_id": number, **{column: f"Review {number} {column}: good pay" for column in TEXT_COLUMNS}}
            for number in range(3)
        ])
        documents = prepare_documents(self.df)
        predictions = documents.copy()
        zero = {theme: (.8 if theme == "pay_benefits" else .05) for theme in THEME_DESCRIPTIONS}
        predictions["zero_shot_scores"] = [dict(zero) for _ in range(len(documents))]
        predictions["zero_shot_labels"] = [["pay_benefits"] for _ in range(len(documents))]
        predictions["bertopic_primary_topic"] = 0
        predictions["bertopic_scores"] = [{0: .8, 1: .05} for _ in range(len(documents))]
        predictions["bertopic_labels"] = [[0] for _ in range(len(documents))]
        metadata = {
            "zero_model": ZERO_SHOT_MODEL, "embedding_model": EMBEDDING_MODEL,
            "themes": THEME_DESCRIPTIONS, "zero_threshold": .5,
            "topic_threshold": .1, "mapping_threshold": .35,
            "min_topic_size": 5, "cluster_selection_method": "leaf", "seed": 42,
            "zero_device": -1, "embedding_device": "cpu", "total_seconds": 99.,
            "input_sha256": sha256(documents[["document_id", "text"]].to_json().encode()).hexdigest(),
        }
        base = {
            "predictions": predictions,
            "topics": pd.DataFrame({"Topic": [0, 1], "Count": [len(documents), 0]}),
            "topic_alignment": pd.DataFrame([
                {"topic_id": 0, "cosine_scores": {"pay_benefits": .8, "management": .05}},
                {"topic_id": 1, "cosine_scores": {"pay_benefits": .05, "management": .8}},
            ]),
            "coverage": pd.DataFrame({"column": list(TEXT_COLUMNS)}),
            "metadata": metadata, "topic_model": None,
        }
        self.result = apply_topic_mapping(base, {0: ["pay_benefits"], 1: ["management"]})
        self.result["metadata"]["mapping_status"] = "provisional_embedding_mapping"
        save_theme_comparison(self.result, self.cache)

    def test_roundtrip_preserves_nested_topic_ids_without_loading_models(self):
        before = set(sys.modules)
        result = load_theme_comparison(self.df, self.cache)
        self.assertIsNone(result["topic_model"])
        self.assertEqual(result["predictions"].iloc[0].bertopic_scores, {0: .8, 1: .05})
        self.assertEqual(result["metadata"]["topic_mapping"], {0: ["pay_benefits"], 1: ["management"]})
        self.assertEqual(result["metadata"]["total_seconds"], 99.)
        self.assertFalse({"torch", "transformers", "bertopic"} & (set(sys.modules) - before))

    def test_rejects_text_order_and_identity_changes(self):
        for column in ["review_id", "review_pros"]:
            with self.subTest(column=column):
                changed = self.df.copy()
                changed[column] = changed[column].astype(str)
                changed.loc[0, column] = "changed"
                with self.assertRaises(ComparisonCacheError):
                    load_theme_comparison(changed, self.cache)
        with self.assertRaises(ComparisonCacheError):
            load_theme_comparison(self.df.iloc[::-1].reset_index(drop=True), self.cache)

    def test_rejects_changed_models_taxonomy_and_discovery_settings(self):
        for settings in [dict(seed=9), dict(min_topic_size=6), dict(zero_model="other"),
                         dict(embedding_model="other"), dict(columns=("review_pros",)),
                         dict(themes={"pay_benefits": "Different description"})]:
            with self.subTest(settings=settings), self.assertRaises(ComparisonCacheError):
                load_theme_comparison(self.df, self.cache, **settings)

    def test_threshold_changes_reuse_scores_and_rebuild_summaries(self):
        result = load_theme_comparison(self.df, self.cache, zero_threshold=.9, topic_threshold=.9)
        self.assertTrue(all(labels == [] for labels in result["predictions"].zero_shot_labels))
        self.assertTrue(all(labels == [] for labels in result["predictions"].bertopic_labels))
        self.assertEqual(result["theme_distribution"]["count"].sum(), 0)
        self.assertTrue(result["agreement"].exact_match.all())
        mapped = load_theme_comparison(self.df, self.cache, mapping_threshold=.9)
        self.assertTrue(all(labels == [] for labels in mapped["predictions"].bertopic_theme_labels))
        self.assertEqual(mapped["metadata"]["mapping_status"], "provisional_embedding_mapping")
        with self.assertRaises(ValueError):
            load_theme_comparison(self.df, self.cache, zero_threshold=0)

    def test_gold_labels_are_recomputed_not_reused(self):
        document = self.result["predictions"].iloc[0].document_id
        annotated = load_theme_comparison(self.df, self.cache, gold={document: ["pay_benefits"]})
        self.assertTrue((annotated["gold_metrics"].n_reviewed == 1).all())
        self.assertTrue((annotated["gold_metrics"].query("average == 'micro'").f1 == 1).all())
        save_theme_comparison(annotated, self.cache)
        unannotated = load_theme_comparison(self.df, self.cache)
        self.assertTrue(unannotated["gold_metrics"].empty)
        self.assertEqual(unannotated["metadata"]["accuracy_status"], "not_measured")

    def test_integrity_hash_detects_edited_tables(self):
        file = self.cache / "predictions.json"
        file.write_text(file.read_text() + " ")
        with self.assertRaisesRegex(ComparisonCacheError, "changed or is incomplete"):
            load_theme_comparison(self.df, self.cache)

    def test_existing_exports_without_manifest_are_supported(self):
        metadata = self.cache / "metadata.json"
        contents = json.loads(metadata.read_text())
        for key in ["cache_format_version", "cache_table_hashes", "cache_table_columns"]:
            contents.pop(key)
        metadata.write_text(json.dumps(contents))
        loaded = load_theme_comparison(self.df, self.cache)
        self.assertEqual(len(loaded["predictions"]), 12)

    def test_cache_miss_never_starts_inference(self):
        with patch("text_engine.model_comparison.compare_theme_models", autospec=True) as run:
            with self.assertRaises(ComparisonCacheError):
                cached_compare_theme_models(self.df, cache_dir=self.cache / "missing")
            run.assert_not_called()

    def test_explicit_recompute_saves_results(self):
        with patch("text_engine.model_comparison.compare_theme_models", autospec=True,
                   return_value=deepcopy(self.result)) as run:
            result = cached_compare_theme_models(self.df, cache_dir=self.cache, recompute=True)
            run.assert_called_once()
            self.assertEqual(result["metadata"]["cache_status"], "computed")
        self.assertEqual(len(load_theme_comparison(self.df, self.cache)["predictions"]), 12)


if __name__ == "__main__":
    unittest.main()
