# Amazon Glassdoor Review Analysis

Part of **Amazon Externship**.

This project examines employee experiences at Amazon fulfillment centers through review text, theme labels, and sentiment analysis.

## Source and scope

The current findings come from [glassdoor_result.ipynb](src/notebook/glassdoor_result.ipynb) and [the revised Glassdoor CSV](<data/processed/theme_and_sentiment_result_glassdoor (1).csv>). Pros and cons theme labels include manual adjustments; sentiment labels and scores are the saved Cardiff model results.

The 127 public Glassdoor reviews were posted from **2024-11-18 to 2025-10-23** (29 in 2024, 98 in 2025). These are posting dates, not collection dates.

## Glassdoor results

**Glassdoor only:** 127 reviews, 417 nonblank text fields, and 91 missing fields. YouTube analysis and the combined conclusions are the next stages; they are not included here.

### Sentiment

Percentages exclude missing text in each field.

| Field | Positive | Neutral | Negative | Missing text |
| --- | ---: | ---: | ---: | ---: |
| Pros | 81 (63.8%) | 38 (29.9%) | 8 (6.3%) | 0 |
| Cons | 5 (3.9%) | 35 (27.6%) | 87 (68.5%) | 0 |
| Summary | 49 (38.9%) | 50 (39.7%) | 27 (21.4%) | 1 |
| Advice to management | 12 (32.4%) | 12 (32.4%) | 13 (35.1%) | 90 |

### Themes

The counts below use the supplied labels, including your manual pros/cons revisions. Entry percentages count each theme at most once per field. A field may have multiple themes.

- **Pros:** **Compensation & Benefits** — 77/127 entries (60.6%); **Praise & Positive Signals** — 59/127 entries (46.5%); **Scheduling Issues** — 25/127 entries (19.7%).
- **Cons:** **High-Velocity Physical Strain & Injury Risk** — 30/127 entries (23.6%); **Scheduling Issues** — 22/127 entries (17.3%); **Workplace Politics, Favoritism & Bias** — 20/127 entries (15.7%).
- **Summary:** **Compensation & Benefits** — 18/126 entries (14.3%); **Praise & Positive Signals** — 4/126 entries (3.2%); **Surveillance-Driven Micromanagement** — 2/126 entries (1.6%); **Workplace Politics, Favoritism & Bias** — 2/126 entries (1.6%).
- **Advice to management:** **Workplace Politics, Favoritism & Bias** — 3/37 entries (8.1%); **Compensation & Benefits** — 2/37 entries (5.4%); **High-Velocity Physical Strain & Injury Risk** — 2/37 entries (5.4%); **Management Support & Communication** — 2/37 entries (5.4%); **Training Gaps** — 2/37 entries (5.4%).

### Theme coverage

| Field | Nonblank text | With a theme | Without a theme | Coverage | Theme assignments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pros | 127 | 124 | 3 | 97.6% | 204 |
| Cons | 127 | 125 | 2 | 98.4% | 188 |
| Summary | 126 | 24 | 102 | 19.0% | 29 |
| Advice to management | 37 | 11 | 26 | 29.7% | 15 |

**Reading the charts:** sentiment pies show the share of nonblank entries. Theme pies show the share of all theme assignments, not the percentage of reviews. Unlabeled text and missing text are reported separately, outside the theme pie.

**Interpretation:** pros are predominantly positive and frequently mention pay/benefits. Cons are predominantly negative; physical strain, scheduling, and politics are the leading stored themes. Summaries are mostly neutral or positive. Advice sentiment is mixed, and only a small subset of advice has recorded themes. The low theme coverage for summary and advice limits conclusions from their theme pies.

## All stored theme counts

Counts below are per nonblank text field. They are multi-label assignments, so column totals can exceed the number of entries.

| Theme | Pros | Cons | Summary | Advice |
| --- | ---: | ---: | ---: | ---: |
| Bathroom Access & Break Restrictions | 0 | 2 | 0 | 0 |
| Compensation & Benefits | 77 | 16 | 18 | 2 |
| Emotional Tone & Voice | 2 | 10 | 0 | 0 |
| General job drawbacks (unspecified) | 0 | 2 | 0 | 0 |
| High-Velocity Physical Strain & Injury Risk | 5 | 30 | 1 | 2 |
| Management Support & Communication | 4 | 16 | 1 | 2 |
| No stated cons | 0 | 4 | 0 | 0 |
| Operational Inflexibility & Burnout | 7 | 17 | 0 | 0 |
| PA Advancement / Promotion Bottleneck | 1 | 5 | 0 | 1 |
| Praise & Positive Signals | 59 | 1 | 4 | 0 |
| Safety & Injury Reporting | 0 | 1 | 0 | 0 |
| Scheduling Issues | 25 | 22 | 0 | 0 |
| Surveillance-Driven Micromanagement | 2 | 11 | 2 | 1 |
| Temporary vs. Long-Term Career | 8 | 15 | 0 | 1 |
| Training Gaps | 8 | 3 | 1 | 2 |
| Work Conditions (Physical) | 4 | 13 | 0 | 1 |
| Workplace Politics, Favoritism & Bias | 2 | 20 | 2 | 3 |

## Pie charts

The notebook begins with the results summary and eight pie charts: sentiment and theme assignment share for each field. The same data and colors are used in the website.

| Field | Sentiment | Theme assignment share |
| --- | --- | --- |
| Pros | [Chart](web/assets/glassdoor/pros-sentiment.png) | [Chart](web/assets/glassdoor/pros-themes.png) |
| Cons | [Chart](web/assets/glassdoor/cons-sentiment.png) | [Chart](web/assets/glassdoor/cons-themes.png) |
| Summary | [Chart](web/assets/glassdoor/summary-sentiment.png) | [Chart](web/assets/glassdoor/summary-themes.png) |
| Advice to management | [Chart](web/assets/glassdoor/advice_to_management-sentiment.png) | [Chart](web/assets/glassdoor/advice_to_management-themes.png) |

## Current limitations

- Summary and advice theme labeling is incomplete; their pies summarize recorded assignments only.
- A missing theme can reflect missing text, an unclear/placeholder entry, or no applicable stored label. It is not automatically a model error.
- Sentiment is predicted for a whole field, not independently for every theme. The existing run used the first 512 characters.
- Selected-class scores are model confidence scores, not verified accuracy. This report is not a new human-versus-model accuracy benchmark.
- These public reviews describe the sample; they do not establish causes of turnover or represent all Amazon employees.

## Next stages

1. Analyze the YouTube material separately.
2. Compare Glassdoor and YouTube findings, respecting their different sources and units.
3. Write the overall findings and recommendations after both analyses are complete.

## Reproduce and view

```sh
.venv-theme/bin/python web/scripts/export_analysis.py --update-readme
python3 -m http.server 4173 --bind 127.0.0.1 --directory web
```

This rebuilds aggregate website data and the eight chart assets from the revised CSV. The README is replaced only when `--update-readme` is supplied. No model inference is run.

- [Result notebook](src/notebook/glassdoor_result.ipynb): current Glassdoor results, charts, and full tables.
- [Analysis notebook](src/notebook/glassdoor.ipynb): exploratory work, model comparisons, and manual-review tools.
- [Website](web/README.md): frontend preview and Vercel setup.
- [Text engine](src/text_engine/): processing, comparison, evaluation, and reporting helpers.
