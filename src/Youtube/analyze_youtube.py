"""Apply the Glassdoor workplace vocabulary and sentiment model to YouTube chunks.

Run with the prepared environment: .venv-theme/bin/python src/Youtube/analyze_youtube.py
Models must already be available in the project's Hugging Face cache. Results
are cached by input, configuration, model revisions and implementation hashes.
"""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from text_engine.theme_config import THEME_KEYWORDS, theme_keywords

SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
THEME_MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
THRESHOLD = 0.5
THEME_DESCRIPTIONS = {
    "High-Velocity Physical Strain & Injury Risk": (
        "physically demanding warehouse work, fast work pace, heavy lifting, repetitive strain or work-related injuries"
    ),
    "Surveillance-Driven Micromanagement": (
        "employee surveillance, productivity tracking, time off task, disciplinary quotas or micromanagement"
    ),
    "Bathroom Access & Break Restrictions": (
        "restricted bathroom breaks, denied restroom access or inadequate workplace bathrooms"
    ),
    "Operational Inflexibility & Burnout": (
        "mandatory overtime, inflexible attendance rules, denied time off or burnout caused by working hours"
    ),
    "Rigid Pay Structure & Caps": "rigid pay scales, capped wages, limited raises or a pay ceiling",
    "Temporary vs. Long-Term Career": (
        "temporary or seasonal employment, job turnover, quitting or long-term career prospects at Amazon"
    ),
    "PA Advancement / Promotion Bottleneck": (
        "the process assistant job role or barriers to promotion and advancement at Amazon"
    ),
    "Safety & Injury Reporting": (
        "workplace safety hazards, accidents, injury reporting, safety investigations or safety procedures"
    ),
    "Compensation & Benefits": "employee pay, wages, salaries, health insurance, bonuses or employment benefits",
    "Training Gaps": "employee training, onboarding, missing instruction or inadequate preparation for a job",
    "Scheduling Issues": "employee work schedules, shifts, working hours or scheduling problems",
    "Work Conditions (Physical)": (
        "physical workplace conditions such as heat, cold, noise, dirt, standing or inadequate equipment"
    ),
    "Emotional Tone & Voice": (
        "a worker's emotions or feelings about their job, such as fear, frustration, stress or appreciation"
    ),
    "Management Support & Communication": (
        "managers, supervisors, leadership support or communication between workers and management"
    ),
    "Workplace Politics, Favoritism & Bias": (
        "workplace politics, favoritism, nepotism, unfair treatment, bias or retaliation against workers"
    ),
    "Praise & Positive Signals": (
        "praise, recommendations or satisfaction about an employer, job, pay, benefits or coworkers"
    ),
}

# Keep the Glassdoor category names. Reuse its broader keyword lists where the
# meanings align, and record a small explicit extension for spoken transcripts.
KEYWORD_ADDITIONS = {
    "High-Velocity Physical Strain & Injury Risk": THEME_KEYWORDS["physical_demand"],
    "Management Support & Communication": THEME_KEYWORDS["management"] + [
        "manage", "supervise", "supervision", "supervisory"],
    "Workplace Politics, Favoritism & Bias": THEME_KEYWORDS["workplace_politics"],
    "Bathroom Access & Break Restrictions": THEME_KEYWORDS["bathroom_access"] + [
        "pee in bottles", "urinate in bottles", "bathroom", "restroom"],
    "Safety & Injury Reporting": ["safety", "accident", "emergency", "death", "dead", "died",
                                  "fatal", "fatality", "amcare", "cpr"],
    "Surveillance-Driven Micromanagement": ["surveillance", "quota", "productivity", "productivity quota"],
    "Temporary vs. Long-Term Career": ["quit", "quitting", "career", "leaving the company"],
    "PA Advancement / Promotion Bottleneck": ["pa position", "promotion", "advancement"],
    "Scheduling Issues": ["overnight", "break time", "10 hour", "12 hour"],
    "Work Conditions (Physical)": ["heat", "hot", "cold", "air conditioning", "ventilation", "temperature",
                                   "dirty bathroom", "dirty restroom"],
    "Emotional Tone & Voice": ["fear", "panic", "anxiety", "dehumanizing", "pride", "hated", "loved"],
    "Praise & Positive Signals": ["favorite position", "favorite job", "love this job", "great place to work"],
}
# Restroom cleanliness belongs to physical conditions, not access restrictions.
# Keep these YouTube overrides separate from the shared Glassdoor vocabulary.
KEYWORD_EXCLUSIONS = {
    "Bathroom Access & Break Restrictions": {"dirty bathroom", "dirty restroom"},
}
ACTIVE_KEYWORDS = {
    theme: [keyword for keyword in dict.fromkeys(keywords + KEYWORD_ADDITIONS.get(theme, []))
            if keyword not in KEYWORD_EXCLUSIONS.get(theme, set())]
    for theme, keywords in theme_keywords.items()
}
# These words need context and semantic corroboration; a literal occurrence
# alone does not establish the workplace meaning of the category.
AMBIGUOUS = {
    "High-Velocity Physical Strain & Injury Risk": {"pace", "athletic", "body", "hurt", "strain", "energy drink", "redbull"},
    "Surveillance-Driven Micromanagement": {"tot", "score", "rate", "scanning", "scanned", "logged", "upt", "u p t"},
    "Operational Inflexibility & Burnout": {"met", "overtime", "unpaid", "upt", "unpaid time off", "10 hour", "12 hour"},
    "Rigid Pay Structure & Caps": {"stuck at"},
    "Temporary vs. Long-Term Career": {"temp", "contract", "one year", "two years", "short-term"},
    "Safety & Injury Reporting": {"reporting", "not reported", "slip", "trip", "fall", "death", "dead", "died", "fatal", "fatality", "emergency"},
    "Compensation & Benefits": {"medical", "healthcare", "retirement"},
    "Training Gaps": {"confused", "no support", "left alone", "felt invisible"},
    "Scheduling Issues": {"hours", "last minute", "short notice", "unpredictable", "weekend"},
    "Work Conditions (Physical)": {"dirty", "smelly", "standing", "lighting", "noise", "hot", "cold", "temperature"},
    "Emotional Tone & Voice": {"unsafe", "i felt", "i was", "loved", "hated", "pride"},
    "Management Support & Communication": {"ignored", "no support", "does not listen", "do not listen", "not heard", "never heard", "retaliation", "intimidation", "bullying", "harassment", "accountability", "no accountability", "held accountable", "disorganized", "disorganization", "poor planning", "no planning"},
    "Workplace Politics, Favoritism & Bias": {"biased", "bias", "partiality", "favorites", "retaliation"},
    "Praise & Positive Signals": {"positive", "recommend", "satisfied", "enjoyed", "teamwork"},
    "Bathroom Access & Break Restrictions": {"bathroom", "restroom", "holding it"},
}


def select_themes(scores, evidence, threshold=THRESHOLD):
    """Use specific keyword evidence; require NLI support for ambiguous evidence."""
    return [theme for theme in THEME_DESCRIPTIONS
            if evidence.get(theme) and (evidence[theme].get("specific_keywords")
                                       or scores.get(theme, 0.0) >= threshold)]


def context_supports(theme, keyword, text):
    """Reject frequent literal matches whose local meaning is unrelated."""
    text = text.lower()
    if keyword in {"i was", "i felt", "met"}:
        return False
    if theme == "Bathroom Access & Break Restrictions" and keyword == "holding it":
        # "Holding it" alone can refer to an object rather than a bodily need.
        return bool(re.search(r"\b(?:bathroom|restroom|toilet|bladder|urinate|pee)\b", text))
    if theme == "Praise & Positive Signals":
        if re.search(r"\b(?:not|never|no|don't|wouldn't|can't)\b(?:\W+\w+){0,3}\W+" + re.escape(keyword), text):
            return False
        if keyword in {"recommend", "satisfied", "enjoyed", "positive"}:
            # Require the praise itself to refer to employment. Merely having
            # an employer name elsewhere in a product recommendation is insufficient.
            target = (
                r"(?:amazon|(?:this|the|my|our)\s+(?:job|company|employer|workplace|team|coworkers?|pay|benefits?)|"
                r"(?:pay|benefits?|coworkers?|team)|work(?:ing)?\s+(?:here|at\s+amazon|for\s+amazon))"
            )
            patterns = {
                "recommend": r"\brecommend(?:ed|ing|s)?\s+(?:(?:that\s+)?you\s+)?" + target + r"\b",
                "satisfied": r"\bsatisfied\s+with\s+" + target + r"\b",
                "enjoyed": r"\benjoy(?:ed|ing|s)?\s+" + target + r"\b",
                "positive": r"\bpositive\s+(?:work(?:ing)?\s+(?:environment|experience)|workplace|job|company|employer|team)\b",
            }
            return bool(re.search(patterns[keyword], text))
    if keyword not in AMBIGUOUS.get(theme, set()):
        return True
    cues = {
        "High-Velocity Physical Strain & Injury Risk": r"work|warehouse|injur|physic|pain|lift|back|body|conveyor",
        "Surveillance-Driven Micromanagement": r"productiv|quota|target|per hour|an hour|time off task|track|monitor|scan rate|write.?up|written up|disciplin",
        "Operational Inflexibility & Burnout": r"mandatory|forced|inflexib|denied|burnout|exhaust|attendance|no time|cannot|can't",
        "Rigid Pay Structure & Caps": r"pay|wage|salary|raise|compensation",
        "Temporary vs. Long-Term Career": r"career|seasonal|temporary|contract|tenure|retention|turnover|quit|employed|employment|work.{0,30}(?:year|month)|(?:year|month).{0,30}work",
        "Safety & Injury Reporting": r"safety|injur|accident|warehouse|amcare|work|driver|employee|cpr|hazard|osha|medical",
        "Compensation & Benefits": r"benefit|insurance|coverage|health.?plan|paid|pay|wage|salary|pension|compensation",
        "Training Gaps": r"train|onboard|mentor|instruct|orientation|learn|first day",
        "Scheduling Issues": r"work|shift|schedule|overtime|break|clock|overnight",
        "Work Conditions (Physical)": r"warehouse|floor|work|equipment|ventilat|heat|air condition|\bbathrooms?\b|\brestrooms?\b",
        "Emotional Tone & Voice": r"\bi\b|\bmy\b|\bwe\b|\bfelt\b|\bfeel\b|worker|employee|job",
        "Management Support & Communication": r"\b(?:manage|manages|managed|managing|manager|managers|management|supervise|supervises|supervised|supervising|supervisor|supervisors|supervision|supervisory|leadership|boss|bosses|hr|amcare|concern|concerns|complaint|complaints)\b",
        "Workplace Politics, Favoritism & Bias": r"workplace|manager|promotion|favoritism|nepotism|treatment|retaliation|bias at work",
        "Praise & Positive Signals": r"job|employer|company|amazon|pay|benefit|cowork|team|work here|working here",
        "Bathroom Access & Break Restrictions": r"\b(?:breaks?|access|restricted|restricting|restrictions?|denied|deny|permission|ask|asked|asking|allowed|allow|waiting|wait|waited)\b|\b(?:hold|holding)\s+(?:my|your|their|our)\s+bladders?\b",
    }
    if theme == "Work Conditions (Physical)" and "dirty dozen" in text and keyword == "dirty":
        return False
    if theme == "Scheduling Issues" and re.search(r"evening hours|hours were predicted", text):
        return False
    return bool(re.search(cues.get(theme, r"(?!)"), text))


def keyword_evidence(texts):
    """Match complete lemmatized words/phrases while preserving negation.

    Whole-word boundaries avoid substring errors such as 'rate' in 'corporate'
    or 'met' in 'something'. Generic phrases like 'I was' are discarded. Avoid
    aggressive stemming, which conflates 'position'/'positive' and 'favorite'/'favoritism'.
    Recorded excerpts always come from the original, unstemmed chunk text.
    """
    import nltk
    nltk.data.path.insert(0, str(ROOT / ".cache/nltk"))
    from nltk.stem import WordNetLemmatizer
    from functools import lru_cache
    lemmatizer = WordNetLemmatizer()

    @lru_cache(maxsize=None)
    def lemma(word):
        return lemmatizer.lemmatize(lemmatizer.lemmatize(word), pos="v")

    def normalize(text):
        return " ".join(lemma(word) for word in re.findall(r"[a-z0-9]+(?:['’][a-z]+)?", text.lower()))

    index = {}
    for theme, keywords in ACTIVE_KEYWORDS.items():
        patterns = {}
        for keyword in keywords:
            normalized = normalize(keyword)
            if normalized:
                patterns.setdefault(normalized, {"keywords": [], "pattern": re.compile(
                    r"(?<!\w)" + re.escape(normalized) + r"(?!\w)")})["keywords"].append(keyword)
        index[theme] = patterns
    evidence_rows = []
    for text in texts:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        prepared = [(sentence, normalize(sentence)) for sentence in sentences]
        evidence = {}
        for theme, patterns in index.items():
            matched_keywords, excerpts = set(), []
            for sentence, cleaned in prepared:
                keywords = {keyword for entry in patterns.values() if entry["pattern"].search(cleaned)
                            for keyword in entry["keywords"] if context_supports(theme, keyword, sentence)}
                if keywords:
                    matched_keywords.update(keywords)
                    excerpts.append(sentence)
            if matched_keywords:
                evidence[theme] = {
                    "keywords": sorted(matched_keywords),
                    "specific_keywords": sorted(matched_keywords - AMBIGUOUS.get(theme, set())),
                    "excerpts": list(dict.fromkeys(excerpts)),
                }
        evidence_rows.append(evidence)
    return evidence_rows


def local_model_paths(model):
    """Find cached tokenizer/config and safe weights, including split snapshots."""
    base = ROOT / ".cache/huggingface/hub" / ("models--" + model.replace("/", "--"))
    snapshots = sorted((base / "snapshots").glob("*"))
    reference = base / "refs/main"
    if reference.is_file():
        preferred = base / "snapshots" / reference.read_text().strip()
        snapshots = [preferred] + [p for p in snapshots if p != preferred]
    config = next((p for p in snapshots if (p / "config.json").is_file()
                   and (p / "sentencepiece.bpe.model").is_file()), None)
    weights = next((p for p in snapshots if (p / "model.safetensors").is_file()), None)
    if config is None or weights is None:
        raise FileNotFoundError(f"Cached tokenizer/config and safetensors required for {model}")
    return config, weights


def score_sentiment(texts, config_path, weights_path, batch_size=8):
    """Use exactly the Cardiff model and raw [:512] input rule from Glassdoor."""
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(config_path, use_fast=False, local_files_only=True)
    config = AutoConfig.from_pretrained(config_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        weights_path, config=config, use_safetensors=True, local_files_only=True)
    classifier = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer,
                          top_k=None, device=-1)
    scores = []
    for offset in range(0, len(texts), batch_size):
        results = classifier([text[:512] for text in texts[offset:offset + batch_size]],
                             batch_size=batch_size)
        for result in results:
            all_scores = {item["label"].lower(): float(item["score"]) for item in result}
            if set(all_scores) != {"negative", "neutral", "positive"}:
                raise ValueError(f"Unexpected sentiment classes: {all_scores}")
            best = max(all_scores, key=all_scores.get)
            scores.append({"sentiment_label": best, "sentiment_score": all_scores[best],
                           "sentiment_scores": all_scores})
        print(f"Sentiment: {len(scores)}/{len(texts)} chunks", flush=True)
    return scores


def analyze(input_path=None, output_path=None, *, refresh=False):
    """Return result rows and run metadata; never force a label or drop a chunk."""
    input_path = Path(input_path or ROOT / "data/processed/youtube_chunks.csv")
    output_path = Path(output_path or ROOT / "data/processed/youtube_theme_sentiment.csv")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Analysis output must differ from the input chunks")
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        chunks = list(csv.DictReader(stream))
    required = {"video_id", "video_title", "chunk_number", "chunk_text"}
    if not chunks or any(not required.issubset(row) or not row["chunk_text"].strip() for row in chunks):
        raise ValueError("Input must contain nonblank chunks with video and chunk identifiers")
    if len({(r["video_id"], r["chunk_number"]) for r in chunks}) != len(chunks):
        raise ValueError("Duplicate video/chunk identities")
    if any(len(r["chunk_text"]) > 512 for r in chunks):
        raise ValueError("Rechunk to <=512 characters to avoid Glassdoor sentiment input truncation")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    theme_config, theme_weights = local_model_paths(THEME_MODEL)
    sentiment_config, sentiment_weights = local_model_paths(SENTIMENT_MODEL)
    if theme_config != theme_weights:
        raise ValueError("The zero-shot model needs a complete local snapshot")
    metadata = {
        "input_sha256": sha256(input_path.read_bytes()).hexdigest(),
        "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "vocabulary_sha256": sha256((ROOT / "src/text_engine/theme_config.py").read_bytes()).hexdigest(),
        "zero_shot_sha256": sha256((ROOT / "src/text_engine/zero-shot.py").read_bytes()).hexdigest(),
        "theme_model": THEME_MODEL, "theme_revision": theme_config.name,
        "sentiment_model": SENTIMENT_MODEL,
        "sentiment_config_revision": sentiment_config.name,
        "sentiment_weights_revision": sentiment_weights.name,
        "glassdoor_theme_keywords": theme_keywords, "additional_keywords": KEYWORD_ADDITIONS,
        "excluded_keywords": {key: sorted(value) for key, value in KEYWORD_EXCLUSIONS.items()},
        "theme_keywords": ACTIVE_KEYWORDS, "theme_descriptions": THEME_DESCRIPTIONS,
        "ambiguous_keywords": {key: sorted(value) for key, value in AMBIGUOUS.items()},
        "keyword_normalization": "whole WordNet-lemmatized words/phrases; preserve negation; context guards",
        "theme_threshold": THRESHOLD,
        "selection_rule": "specific contextual keyword evidence OR ambiguous contextual keyword evidence AND NLI score >= 0.5",
        "sentiment_input": "raw chunk text[:512], exactly as in Glassdoor; all current chunks fit",
        "unit": "overlapping transcript chunk; not an independent worker or video",
    }
    cache = ROOT / ".cache/youtube_analysis"
    cache.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    scores_path = cache / f"{fingerprint}.json"
    if scores_path.exists() and not refresh:
        scored = json.loads(scores_path.read_text())
        print("Loaded matching theme and sentiment scores from cache.", flush=True)
    else:
        from text_engine import classify_zero_shot
        import torch
        torch.set_num_threads(4)
        texts = [row["chunk_text"] for row in chunks]
        evidence = keyword_evidence(texts)
        theme_cache = cache / f"{fingerprint}_themes.json"
        if theme_cache.exists() and not refresh:
            theme_scores = json.loads(theme_cache.read_text())
            print("Loaded matching intermediate theme scores.", flush=True)
        else:
            theme_scores = classify_zero_shot(
                texts, themes=THEME_DESCRIPTIONS, model=str(theme_config), batch_size=8)["scores"]
            theme_cache.write_text(json.dumps(theme_scores, ensure_ascii=False, allow_nan=False))
        sentiment = score_sentiment(texts, sentiment_config, sentiment_weights)
        scored = {"theme_scores": theme_scores, "keyword_evidence": evidence, "sentiment": sentiment}
        scores_path.write_text(json.dumps(scored, ensure_ascii=False, allow_nan=False))
    results = []
    for chunk, scores, evidence, sentiment in zip(
            chunks, scored["theme_scores"], scored["keyword_evidence"], scored["sentiment"], strict=True):
        selected = select_themes(scores, evidence)
        results.append({**chunk, "themes": selected, "theme_count": len(selected),
                        "theme_evidence": {theme: evidence[theme] for theme in selected},
                        "theme_scores": scores, "keyword_candidates": evidence,
                        "theme_status": "classified" if selected else "no_supported_theme",
                        **sentiment})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_fields = {"themes", "theme_evidence", "theme_scores", "keyword_candidates", "sentiment_scores"}
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        for row in results:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if key in json_fields else value for key, value in row.items()})
    output_path.with_suffix(".json").write_text(json.dumps(
        {"metadata": metadata, "results": results}, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Saved {len(results)} chunks; {sum(not r['themes'] for r in results)} without a theme.", flush=True)
    return results, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Recompute cached model scores")
    arguments = parser.parse_args()
    analyze(refresh=arguments.refresh)
