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

From the repository root:

```sh
.venv-theme/bin/python web/scripts/export_analysis.py
# Also replace the main README findings with this same report:
.venv-theme/bin/python web/scripts/export_analysis.py --update-readme
```

The exporter requires Matplotlib for chart rendering. It does not load NLP
models or NLTK resources, download weights, or modify source datasets. Run the
result notebook separately to refresh its embedded outputs after changing the CSV.

It writes `web/data/analysis.json` and eight pie charts (each as PNG and SVG) using:

- `data/processed/theme_and_sentiment_result_glassdoor (1).csv`: revised themes,
  saved sentiment, and text availability for pros, cons, summary, and advice.
- `data/raw/glass_reviews.csv`: review posting dates, checked against the result IDs.
- `src/text_engine/result_report.py`: the shared aggregation and plotting functions
  used at the beginning of `src/notebook/glassdoor_result.ipynb`.

The exporter validates unique review identities, sentiment labels and scores,
and the treatment of missing text. The frontend checks aggregate totals and
theme denominators before rendering. Only aggregate results are published;
the CSV SHA-256 identifies the source snapshot.

## Content and interpretation

- Review posting dates span **November 18, 2024 – October 23, 2025**. These are
  posting dates, not collection dates. Reading the raw ISO dates recovers all
  reviews: 29 in 2024 and 98 in 2025.
- All findings are labeled **Glassdoor only**. YouTube analysis is the next
  chapter; overall conclusions follow both sources.
- Theme labels come from the revised CSV, including manual pros/cons adjustments.
  They are not presented as new keyword, zero-shot, or BERTopic predictions.
- The four field tabs select the corresponding theme pie and bars. Pies divide
  theme assignments; bars use nonblank entries. Multiple themes per entry are
  allowed. All recorded themes remain included, even for small slices.
- Unlabeled text is excluded from theme pies and shown in coverage. Coverage is
  97.6% for pros, 98.4% for cons, 19.0% for summary, and 29.7% for advice.
- Four sentiment pies show positive, neutral, and negative shares. Exact counts
  are available below the charts.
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
  report-data.mjs              Aggregate data validation
  assets/favicon.svg          Local site icon
  assets/glassdoor/            Eight charts, detailed PNG + compact SVG versions
  data/analysis.json          Generated aggregate results
  scripts/export_analysis.py  Local data refresh script
  vercel.json                 Static hosting configuration
  .vercelignore               Files excluded from deployment
```
