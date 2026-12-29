"""Chunk YouTube transcripts without downloading models or extra packages.

Run from any directory: python /path/to/src/Youtube/chunk_youtube.py
Lengths include overlap. Paragraphs and sentences take priority over the
350-character minimum; long sentences use word boundaries to stay within 450.
Topic changes use explicit transition phrases, not semantic topic detection.
"""

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data/raw/youtube_transcripts.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/youtube_chunks.csv"
FIELDS = ["video_id", "video_title", "chunk_number", "total_chunks", "chunk_text",
          "character_count", "overlap_characters", "start_char", "end_char"]
SENTENCE_END = re.compile(r'''[.!?]+["'”’)]*(?=\s|$)''')
TOPIC_START = re.compile(
    r"(?:moving on\b|on another note\b|turning to\b|as for\b|"
    r"when it comes to\b|regarding\b|next[, :]|now let['’]s talk about\b)",
    re.IGNORECASE,
)


def normalize_text(text):
    """Keep paragraph breaks, case and punctuation; collapse other whitespace."""
    paragraphs = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n\n".join(" ".join(p.split()) for p in paragraphs if p.strip())


def chunk_text(text, min_chars=350, max_chars=450, overlap=50):
    """Return chunks with offsets into normalized text (end is exclusive).

    Prefer paragraph, explicit topic-transition, then sentence boundaries inside
    the requested range. If none fit, keep an earlier complete sentence where
    possible. Short final chunks are retained. Unbroken tokens can be split.
    Overlap repeats approximately 50 characters, preferring a whole short
    sentence or otherwise whole words. It never crosses between videos.
    """
    if not 0 <= overlap < min_chars <= max_chars:
        raise ValueError("Require 0 <= overlap < min_chars <= max_chars")
    text = normalize_text(text)
    paragraph_ends = [m.start() for m in re.finditer(r"\n\n", text)]
    sentence_ends = [m.end() for m in SENTENCE_END.finditer(text)]
    topic_ends = []
    for end in sentence_ends:
        if TOPIC_START.match(text[end:].lstrip()):
            topic_ends.append(end)
    word_ends = [m.end() for m in re.finditer(r"\S+", text)]
    sentence_starts = [m.end() for m in re.finditer(r'''[.!?]+["'”’)]*\s+''', text)]
    chunks = []
    start = previous_end = 0
    target = (min_chars + max_chars) // 2

    while start < len(text):
        limit = min(start + max_chars, len(text))
        end = None
        if limit == len(text):
            end = limit
        else:
            for boundaries in (paragraph_ends, topic_ends, sentence_ends):
                candidates = [b for b in boundaries
                              if start + min_chars <= b <= limit and b > previous_end]
                if candidates:
                    end = min(candidates, key=lambda b: abs(b - start - target))
                    break
            if end is None:
                # Avoid cutting a sentence when a shorter complete one fits.
                candidates = [b for b in sentence_ends + paragraph_ends
                              if max(previous_end, start + overlap) < b <= limit]
                if candidates:
                    end = max(candidates)
            if end is None:
                candidates = [b for b in word_ends if previous_end < b <= limit]
                end = max(candidates, default=limit)

        while end > start and text[end - 1].isspace():
            end -= 1
        chunks.append({
            "chunk_text": text[start:end], "character_count": end - start,
            "overlap_characters": max(0, previous_end - start),
            "start_char": start, "end_char": end,
        })
        if end == len(text):
            break
        if overlap:
            # Prefer a complete trailing sentence when it is close to the target.
            candidates = [b for b in sentence_starts if start < b < end
                          and overlap * 0.5 <= end - b <= overlap * 1.5]
            if not candidates:
                candidates = [m.start() + start for m in re.finditer(r"\S+", text[start:end])
                              if m.start() > 0]
            next_start = min(candidates, key=lambda b: abs(end - b - overlap), default=end)
        else:
            next_start = end
        previous_end = end
        start = next_start
        while start < len(text) and text[start].isspace():
            start += 1
    return chunks


def chunk_csv(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT, *,
              min_chars=350, max_chars=450, overlap=50):
    """Write chunk rows and return (chunks, per-video counts), including empty videos."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output must differ from the input transcript CSV")
    if not 0 <= overlap < min_chars <= max_chars:
        raise ValueError("Require 0 <= overlap < min_chars <= max_chars")
    all_chunks, summary = [], []
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"Folder name", "original_script"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Input CSV must contain columns: {', '.join(sorted(required))}")
        for video_id, row in enumerate(reader, start=1):
            title = (row["Folder name"] or "").strip() or f"Untitled video {video_id}"
            chunks = chunk_text(row["original_script"] or "", min_chars, max_chars, overlap)
            summary.append({"video_id": video_id, "video_title": title, "chunks": len(chunks)})
            for number, chunk in enumerate(chunks, start=1):
                all_chunks.append({"video_id": video_id, "video_title": title,
                                   "chunk_number": number, "total_chunks": len(chunks), **chunk})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_chunks)
    return all_chunks, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-chars", type=int, default=350)
    parser.add_argument("--max-chars", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()
    chunks, summary = chunk_csv(args.input, args.output, min_chars=args.min_chars,
                                max_chars=args.max_chars, overlap=args.overlap)
    print(f"Total chunks: {len(chunks):,} across {len(summary)} videos")
    for video in summary:
        print(f"{video['video_title']}: {video['chunks']} chunks")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
