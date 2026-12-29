"""Check transcript coverage, boundary choices and video attribution."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/Youtube"))
from chunk_youtube import chunk_csv, chunk_text, normalize_text


class YoutubeChunkingTests(unittest.TestCase):
    def assert_coverage(self, text):
        normalized = normalize_text(text)
        chunks = chunk_text(text)
        previous_end = 0
        for chunk in chunks:
            start, end = chunk["start_char"], chunk["end_char"]
            self.assertGreater(end, previous_end)
            self.assertFalse(normalized[previous_end:start].strip())
            self.assertEqual(chunk["chunk_text"], normalized[start:end])
            self.assertEqual(chunk["character_count"], end - start)
            self.assertLessEqual(end - start, 450)
            self.assertEqual(chunk["overlap_characters"], max(0, previous_end - start))
            previous_end = end
        self.assertEqual(previous_end, len(normalized))
        return chunks

    def test_no_text_loss_with_overlap_long_sentences_or_unbroken_tokens(self):
        for text in ["", "Short transcript.", "warehouse work " * 300,
                     "x" * 1400, ("A complete sentence about work. " * 60),
                     "first paragraph " * 30 + "\n\n" + "second paragraph " * 40]:
            with self.subTest(text=text[:30]):
                self.assert_coverage(text)
        chunks = chunk_text("warehouse work " * 300)
        self.assertTrue(all(350 <= c["character_count"] <= 450 for c in chunks[:-1]))
        self.assertTrue(all(40 <= c["overlap_characters"] <= 60 for c in chunks[1:]))

    def test_paragraph_boundary_precedes_closer_sentence_boundary(self):
        paragraph = "a" * 359 + "."
        text = paragraph + "\n\n" + "b" * 38 + ". " + "c" * 400 + "."
        self.assertEqual(chunk_text(text)[0]["chunk_text"], paragraph)

    def test_explicit_topic_transition_is_preferred(self):
        first = "a" * 359 + "."
        text = first + " Moving on, " + "b" * 27 + ". " + "c" * 400 + "."
        self.assertEqual(chunk_text(text)[0]["chunk_text"], first)

    def test_shorter_chunk_preserves_sentences(self):
        text = "a" * 299 + ". " + "b" * 299 + "."
        chunks = self.assert_coverage(text)
        self.assertEqual(chunks[0]["character_count"], 300)

    def test_csv_keeps_duplicate_titles_separate_and_counts_blank_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / "in.csv", Path(directory) / "out.csv"
            with source.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=["Folder name", "original_script"])
                writer.writeheader()
                writer.writerows([{"Folder name": "Same title", "original_script": text}
                                  for text in ["word " * 250, "Short.", " "]])
            chunks, summary = chunk_csv(source, destination)
            self.assertEqual(summary[-1]["chunks"], 0)
            self.assertEqual(sum(v["chunks"] for v in summary), len(chunks))
            for video in summary:
                group = [c for c in chunks if c["video_id"] == video["video_id"]]
                self.assertEqual([c["chunk_number"] for c in group], list(range(1, len(group) + 1)))
                self.assertTrue(all(c["total_chunks"] == len(group) for c in group))
            with destination.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), len(chunks))
            with self.assertRaises(ValueError):
                chunk_csv(source, source)

    def test_invalid_configuration(self):
        for options in [{"overlap": 350}, {"overlap": -1}, {"min_chars": 500}]:
            with self.assertRaises(ValueError):
                chunk_text("Sample.", **options)


if __name__ == "__main__":
    unittest.main()
