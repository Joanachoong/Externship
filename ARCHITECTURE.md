# Architecture

This project analyzes Amazon employee experiences in Glassdoor reviews and YouTube transcripts. It combines pretrained language models, explicit theme rules, human review, and notebook reports. Model inference runs locally; no transformer weights are fine-tuned on the project data.

The Glassdoor workflow starts with **zero-shot classification against predefined themes**, then uses **BERTopic to discover recurring topics independently**. **Sentiment analysis is a separate prediction for each text field.** The revised report includes manual theme edits, so model predictions and reported labels have separate sources.

## Glassdoor pipeline

The diagram shows the logical data flow. Zero-shot scoring runs before BERTopic inside the comparison function; the branches do not indicate concurrent execution. The dashed connection represents manual curation rather than an automated export.

```mermaid
flowchart TD
    A["Raw Glassdoor CSV"] --> B["Prepare nonblank review fields<br/>Keep review ID and source field"]
    B --> C["1. Zero-shot classification<br/>Score predefined workplace themes"]
    B --> D["2. BERTopic discovery<br/>Find recurring topics from the text"]
    B --> E["3. Cardiff sentiment model<br/>Positive, neutral and negative scores"]
    B --> K["Keyword baseline<br/>Inspect explicit theme evidence"]
    C --> F["Compare theme outputs<br/>Inspect scores, keywords and unlabeled text"]
    D --> F
    K --> F
    F -. "Manual theme curation" .-> G["Revised Glassdoor results CSV<br/>Theme labels and saved sentiment"]
    E --> G
    G --> H["Shared report builder"]
    H --> I["Results notebook"]
    H --> J["Website tables and charts"]
```

### 1. Prepare review fields

Input: [`data/raw/glass_reviews.csv`](data/raw/glass_reviews.csv).

The current dataset contains 127 reviews and 417 nonblank text fields:

| Source field | Nonblank fields | Meaning |
| --- | ---: | --- |
| `review_pros` | 127 | Positive experiences |
| `review_cons` | 127 | Difficulties and criticisms |
| `summary` | 126 | Overall review summary |
| `advice_to_management` | 37 | Suggestions for management |

Each populated field becomes a document with its review ID, row position, and source column. Pros and cons retain their own predictions. Missing fields are excluded from theme inference and from nonblank-field percentages; sentiment represents blank fields as `EMPTY`.

Transformer inputs preserve natural wording, punctuation, and negation. Long fields use tokenizer-based splitting for semantic theme analysis. The separate lexical baseline uses its own cleaning process.

### 2. Start with zero-shot theme classification

Implementation: [`src/text_engine/zero-shot.py`](src/text_engine/zero-shot.py).

Model: `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`.

The classifier evaluates the text against a description of each candidate theme, using a hypothesis such as:

> This text discusses pay and employee benefits.

The shared semantic comparison currently uses nine theme IDs: `physical_demand`, `management`, `workplace_politics`, `bathroom_access`, `work_pace`, `career_growth`, `pay_benefits`, `schedule_flexibility`, and `culture_people`.

Each candidate is scored independently with `multi_label=True`. Every theme scoring at least **0.5** is selected. A field can receive several themes or an empty list; there is no forced winner or fixed label cap. Theme scores do not need to sum to one.

For long fields, the helper uses a 256-content-token budget and retains each theme's highest score across that field's chunks. Full scores are saved alongside selected labels so thresholds and borderline cases remain inspectable.

**Why this approach:** predefined descriptions provide an initial classification baseline without requiring a locally labeled training set. The threshold is a starting rule, not a measured accuracy guarantee.

### 3. Discover topics independently with BERTopic

Implementation: [`src/text_engine/model_comparison.py`](src/text_engine/model_comparison.py).

The discovery path uses:

```text
Natural-language review fields
    → multilingual MiniLM sentence embeddings
    → UMAP dimension reduction
    → HDBSCAN clustering
    → c-TF-IDF keywords describing each topic
```

The sentence encoder is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. For a long field, chunk embeddings are averaged and normalized to produce one field vector.

BERTopic forms clusters from the review text without using zero-shot predictions or predefined theme descriptions as clustering labels. After discovery, topic keywords are compared with theme descriptions to propose mappings into the shared vocabulary. The default cosine-similarity cutoff is **0.35**. Approximate topic weights use a separate **0.1** assignment threshold; these scores have different meanings.

The notebook retains an earlier pooled comparison and provides a comparison that fits each review column independently. Its model export prefers the independent results when available. Topic IDs belong to their fitted run and cannot be treated as stable category IDs across refits or columns.

**Why this approach:** discovery can expose recurring concerns outside the predefined vocabulary. Proposed mappings and outliers require review; agreement between two methods does not establish which method is correct.

### 4. Inspect keywords and curate reporting labels

Vocabulary: [`src/text_engine/theme_config.py`](src/text_engine/theme_config.py). Lexical matcher: [`src/text_engine/theme.py`](src/text_engine/theme.py).

The repository contains distinct label systems:

| Label system | Role |
| --- | --- |
| Nine predefined semantic themes | Zero-shot classification and topic-mapping comparison |
| Discovered BERTopic IDs and names | Exploratory topics specific to a fitted run |
| Expanded workplace categories | Detailed keyword vocabulary and named categories used alongside the revised reporting labels |

The Glassdoor lexical baseline normalizes text and keywords, then checks substrings. Its matches are diagnostic evidence and can produce false positives. It is not an automatic keyword gate on every Glassdoor zero-shot prediction.

The reporting source is [`data/processed/theme_and_sentiment_result_glassdoor (1).csv`](<data/processed/theme_and_sentiment_result_glassdoor (1).csv>). Its pros and cons themes include manual adjustments. The repository does not yet encode a complete reproducible transformation from model outputs to every theme label in that revised file. Rerunning model inference therefore does not recreate every curated reporting label automatically.

### 5. Predict sentiment for each field

Implementation: the sentiment cells in [`src/notebook/glassdoor.ipynb`](src/notebook/glassdoor.ipynb).

Model: `cardiffnlp/twitter-xlm-roberta-base-sentiment`.

The Transformers sentiment pipeline uses the original field text, `use_fast=False`, safe model weights, CPU inference, and `top_k=None` to return all three class scores. It stores:

- The highest-scoring label: positive, neutral, or negative.
- The selected label's score.
- All three sentiment class scores.

The existing Glassdoor function passes **the first 512 characters** of each field. This is a character slice, not a tokenizer limit; later text in longer fields does not contribute to its sentiment prediction. Semantic theme chunking does not remove that sentiment limitation.

Sentiment is predicted independently of theme labels and source-column names. A pros field can receive a negative prediction, and mentioning pay does not automatically imply positive sentiment. The selected score represents model confidence, not sentiment severity or verified accuracy. Historical TextBlob experiments are separate from this Cardiff workflow.

## Reporting and reproducibility

[`src/text_engine/comparison_cache.py`](src/text_engine/comparison_cache.py) saves theme predictions, scores, topics, configuration, and integrity metadata under `.cache/theme_comparison/`. Cached comparisons check their source and configuration before reuse. The cache is ignored by Git and must be preserved separately when sharing experimental outputs.

[`src/text_engine/result_report.py`](src/text_engine/result_report.py) reads the revised reporting CSV and validates IDs, labels, scores, and missing text. It supplies aggregate results to [`glassdoor_result.ipynb`](src/notebook/glassdoor_result.ipynb) and the website export. Reporting does not rerun models or silently add theme labels.

Sentiment percentages use nonblank fields as the denominator. Theme coverage reports labeled and unlabeled fields separately. Theme pie charts show the share of theme assignments; a field with several themes contributes to several assignments. These are field-level observations, not independent workers.

From the repository root, with the prepared environment and model cache:

```bash
# Reuse the saved pooled theme comparison.
.venv-theme/bin/python scripts/run_theme_comparison.py

# Explicitly rerun that comparison; this replaces its saved experiment.
.venv-theme/bin/python scripts/run_theme_comparison.py --recompute

# Rebuild website aggregates and chart assets from the revised reporting CSV.
.venv-theme/bin/python web/scripts/export_analysis.py
```

These commands do not regenerate the manually revised theme file or rerun Glassdoor sentiment. Those activities have separate notebook and review steps.

## Extension to YouTube

[`src/Youtube/chunk_youtube.py`](src/Youtube/chunk_youtube.py) prepares transcript chunks targeting 350–450 characters with about 50 characters of overlap, preserving video identity and chunk numbering. [`src/Youtube/analyze_youtube.py`](src/Youtube/analyze_youtube.py) reuses the expanded workplace categories and the Cardiff sentiment checkpoint.

The YouTube theme policy adds explicit keyword evidence and context rules: specific accepted keywords can assign a theme directly; ambiguous matches also require zero-shot relevance of at least 0.5. This is a distinct policy from the Glassdoor semantic baseline. Every chunk receives sentiment, including those without themes. [`youtube.ipynb`](src/Youtube/youtube.ipynb) displays full results and prints every unclassified chunk for review.

The transcript chunks fit the existing 512-character sentiment slice. Overlap intentionally repeats text, so chunk totals should not be interpreted as unique statements, independent workers, or video-level sentiment.

## Evaluation and project boundaries

Automated checks cover input identities, keyword rules, chunk coverage, score validity, and reporting consistency. They establish implementation behavior, not classification accuracy. Reliable accuracy claims require independently annotated fields or chunks, an agreed rubric, and precision/recall/F1 evaluation. Manual reporting edits are not automatically held-out reference labels.

Current limitations include the Glassdoor sentiment truncation, heuristic keyword rules, provisional topic mappings, and incomplete provenance for some curated labels. Future work should prioritize labeled evaluation, explicit curation records, and full-text sentiment handling.

## Interview walkthrough

> I built a local text-analysis pipeline for employee-experience data. I started with zero-shot classification to score predefined workplace themes without training a classifier on this small dataset. I used BERTopic independently to explore recurring topics beyond that vocabulary, and a separate Cardiff model to predict sentiment for each review field. I preserved source identities, scores, and missing-label cases for inspection. The final Glassdoor report uses a revised file with manual theme edits. I then extended the approach to YouTube chunks with explicit keyword evidence and context rules. Model confidence and agreement help prioritize review; accuracy still needs a labeled evaluation.
