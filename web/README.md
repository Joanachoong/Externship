# Amazon Externship website

A frontend-only research presentation built with HTML, CSS, and JavaScript. The
site uses local aggregate JSON, system fonts, and a small SVG illustration. It
does not need npm, a build step, API keys, or model inference to run.

## Preview locally

From the repository root:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory web
```

Open **http://127.0.0.1:4173**. Use a local HTTP server because browsers restrict
loading JSON when opening `index.html` directly with a `file:` URL.

## Deploy to Vercel

Import the repository as a Vercel project with these settings:

| Setting | Value |
| --- | --- |
| Root Directory | `web` |
| Framework Preset | Other |
| Build Command | Override enabled; leave empty |
| Output Directory | `.` |

The included `vercel.json` configures a static deployment. No environment variables
or server functions are required. `scripts/` and this README are excluded by
`.vercelignore`. Deployment is a separate action from building the site locally.

Reference: [Vercel static build configuration](https://vercel.com/docs/builds/configure-a-build).

## Refresh the analysis

From the repository root, after updating and executing the analysis notebook:

```sh
.venv-theme/bin/python web/scripts/export_analysis.py
```

The exporter requires the project's existing NLP dependencies and cached NLTK
resources in `.cache/nltk/`. A Python environment with `requirements.txt`
installed can be used instead of `.venv-theme`. The exporter never downloads or
runs transformer models and does not modify the notebook or source datasets.

It writes `data/analysis.json` using:

- `data/raw/glass_reviews.csv`: dates, field availability, and ratings.
- `src/text_engine/`: the current keyword matching implementation.
- `data/processed/glassdoor_data_sentiment_with_theme.csv`: saved field-level
  sentiment labels and separate-column discovered topic assignments.
- The executed independent-column comparison cell in `src/notebook/glassdoor.ipynb`:
  zero-shot and provisionally mapped BERTopic counts. The older pooled cache is
  deliberately not used for these comparison charts.

The exporter checks review identities and text, sentiment totals, all 72 saved
semantic distribution rows, and denominator/percentage consistency. It fails if
the independent comparison output is missing or incomplete. Only aggregate data
is published. Source hashes are included for tracing the input snapshot.

## Content and interpretation

- Review posting dates span **November 18, 2024 – October 23, 2025**. These are
  posting dates, not collection dates. Reading the raw ISO dates recovers all
  reviews: 29 in 2024 and 98 in 2025.
- YouTube is described as qualitative project context. All displayed charts
  represent Glassdoor results.
- Theme charts default to the keyword baseline. Each field can count once toward
  several themes. Percentages use that field's nonblank entry count.
- The zero-shot and mapped BERTopic selectors display the saved independent-column
  run. Topic IDs are local to each field. Automatic topic mappings remain
  provisional; mapped zero counts do not establish that an issue is absent.
- Topic cards show selected approximate topic assignments, not hard cluster sizes
  or counts of unique reviewers across fields. Their short titles describe
  exported keyword groups, and the source keywords remain visible.
- Sentiment percentages exclude missing text. Labels describe the whole field,
  not individual themes. The existing sentiment run uses the first 512 characters.
- The improvement section covers full-text sentiment, theme-specific sentiment,
  and cross-source comparison, as requested.

## Files

```text
web/
  index.html                  Page structure and content
  styles.css                  Responsive layout and visual design
  app.js                      Charts, tabs, tooltips, and navigation
  assets/favicon.svg          Local site icon
  data/analysis.json          Generated aggregate results
  scripts/export_analysis.py  Local data refresh script
  vercel.json                 Static hosting configuration
  .vercelignore               Files excluded from deployment
```
