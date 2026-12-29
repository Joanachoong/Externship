"""One source of Glassdoor result statistics for the notebook, website and README.

This module reads the provided CSV. It never runs a sentiment/theme model or
adds labels. Sentiment pies partition nonblank entries; theme pies partition
theme assignments, with unlabeled-text coverage reported separately.
"""

import csv
import hashlib
import json
import math
import re
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

RESULTS_FILENAME = "theme_and_sentiment_result_glassdoor (1).csv"
FIELD_TITLES = {"pros": "Pros", "cons": "Cons", "summary": "Summary",
                "advice_to_management": "Advice to management"}
SENTIMENTS = ("positive", "neutral", "negative")
SENTIMENT_COLORS = {"positive": "#4d8171", "neutral": "#b5c0bf", "negative": "#b86d56"}
THEME_COLORS = {
    "Compensation & Benefits": "#d58a45", "Praise & Positive Signals": "#5f8f78",
    "Scheduling Issues": "#7f9bab", "High-Velocity Physical Strain & Injury Risk": "#b86b55",
    "Workplace Politics, Favoritism & Bias": "#8c79a6", "Operational Inflexibility & Burnout": "#baa463",
    "Management Support & Communication": "#57776c", "Temporary vs. Long-Term Career": "#769c95",
    "Training Gaps": "#b18b9c", "Work Conditions (Physical)": "#8f9b65",
    "Surveillance-Driven Micromanagement": "#a56b83", "PA Advancement / Promotion Bottleneck": "#7d83aa",
    "Bathroom Access & Break Restrictions": "#b4a281", "Emotional Tone & Voice": "#6c8eaa",
    "General job drawbacks (unspecified)": "#a4a8b5", "No stated cons": "#a2bfa5",
    "Safety & Injury Reporting": "#c3a380",
}


def parse_theme_labels(value):
    text = str(value).strip() if value is not None else ""
    if not text:
        return []
    labels = json.loads(text) if text.startswith("[") else text.split(";")
    if not isinstance(labels, list) or any(not isinstance(label, str) for label in labels):
        raise ValueError(f"Invalid theme cell: {value!r}")
    return list(dict.fromkeys(label.strip() for label in labels if label.strip()))


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _percent(count, total):
    return round(100 * count / total, 1) if total else 0.0


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def build_glassdoor_report(source_path, *, raw_path=None):
    """Return aggregate-only, JSON-safe results from the revised supplied file."""
    source_path = Path(source_path)
    rows = _read_csv(source_path)
    if not rows:
        raise ValueError("The results CSV is empty.")
    ids = [str(row.get("review_id", "")).strip() for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Review IDs must be present and unique.")
    all_names = set()
    prepared = []
    for row in rows:
        review = {"review_id": str(row["review_id"]), "fields": {}}
        for field in FIELD_TITLES:
            required = [field, f"{field}_themes", f"{field}_sentiment_label", f"{field}_sentiment_score"]
            if set(required) - set(row):
                raise ValueError(f"Missing required columns for {field}.")
            text = row[field]
            themes = parse_theme_labels(row[f"{field}_themes"])
            label = row[f"{field}_sentiment_label"].strip().lower()
            score_text = row[f"{field}_sentiment_score"].strip()
            score = float(score_text) if score_text else None
            present = bool(text.strip())
            if present and (label not in SENTIMENTS or score is None or not math.isfinite(score) or not 0 <= score <= 1):
                raise ValueError(f"Invalid sentiment result: review {row['review_id']}, {field}.")
            if not present and (themes or label not in ("", "empty") or score is not None):
                raise ValueError(f"Blank text has unexpected results: review {row['review_id']}, {field}.")
            all_names.update(themes)
            review["fields"][field] = {"present": present, "themes": themes, "sentiment": label}
        prepared.append(review)

    colors = ["#697d92", "#b99574", "#729c8e", "#ad8eae", "#a7a471"]
    themes = [{"id": _slug(name), "title": name,
               "color": THEME_COLORS.get(name, colors[index % len(colors)])}
              for index, name in enumerate(sorted(all_names))]
    if len({theme["id"] for theme in themes}) != len(themes):
        raise ValueError("Different theme names produced the same identifier.")
    lookup = {theme["title"]: theme for theme in themes}
    fields, distributions = [], []
    for field, title in FIELD_TITLES.items():
        valid = [review["fields"][field] for review in prepared if review["fields"][field]["present"]]
        counts = Counter(theme for entry in valid for theme in entry["themes"])
        sentiment = Counter(entry["sentiment"] for entry in valid)
        assignments = sum(counts.values())
        labeled = sum(bool(entry["themes"]) for entry in valid)
        ranked = []
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            ranked.append({**lookup[name], "count": count,
                           "percent": _percent(count, len(valid)),
                           "assignmentPercent": _percent(count, assignments)})
        for theme in themes:
            distributions.append({"field": field, "theme": theme["id"], "count": counts[theme["title"]],
                                  "percent": _percent(counts[theme["title"]], len(valid)),
                                  "assignmentPercent": _percent(counts[theme["title"]], assignments)})
        fields.append({
            "id": field, "title": title, "available": len(valid), "missing": len(rows) - len(valid),
            "sentiment": {label: sentiment[label] for label in SENTIMENTS},
            "sentimentPercentages": {label: _percent(sentiment[label], len(valid)) for label in SENTIMENTS},
            "themes": ranked, "themeAssignments": assignments,
            "coverage": {"labeled": labeled, "unlabeled": len(valid) - labeled,
                         "percent": _percent(labeled, len(valid))},
            "charts": {kind: f"assets/glassdoor/{field}-{kind}.svg" for kind in ("sentiment", "themes")},
        })

    focused = {}
    for key, name in {"physical_demand": "High-Velocity Physical Strain & Injury Risk",
                      "workplace_politics": "Workplace Politics, Favoritism & Bias"}.items():
        matching = [(review["review_id"], field) for review in prepared for field in FIELD_TITLES
                    if name in review["fields"][field]["themes"]]
        focused[key] = {"theme": _slug(name), "title": name, "fieldCount": len(matching),
                        "reviewCount": len({review_id for review_id, _ in matching})}

    period = None
    if raw_path is not None:
        raw_rows = _read_csv(raw_path)
        raw_ids = {row[next(iter(row))] for row in raw_rows}
        if raw_ids != set(ids):
            raise ValueError("The raw posting dates do not refer to the same review IDs.")
        dates = [datetime.fromisoformat(row["rating_date"].replace("Z", "+00:00")).date() for row in raw_rows]
        period = {"start": min(dates).isoformat(), "end": max(dates).isoformat(),
                  "years": dict(sorted(Counter(str(date.year) for date in dates).items()))}
    return {
        "schemaVersion": 2,
        "meta": {
            "title": "Amazon Glassdoor Review Analysis", "chartScope": "Glassdoor only",
            "sourceCsv": f"data/processed/{source_path.name}", "sourceNotebook": "src/notebook/glassdoor_result.ipynb",
            "sourceSha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "reviewCount": len(rows), "nonblankFields": sum(field["available"] for field in fields),
            "missingFields": sum(field["missing"] for field in fields), "period": period,
            "labeling": "Provided CSV themes, including manual revisions to pros and cons; saved model sentiment.",
            "sentimentModel": "cardiffnlp/twitter-xlm-roberta-base-sentiment", "sentimentCharacterLimit": 512,
            "sentimentPieDenominator": "Nonblank text entries in the selected field",
            "themePieDenominator": "Theme assignments in the selected field; one entry may have several themes",
            "themeBarDenominator": "All nonblank text entries in the selected field",
            "stages": {"glassdoor": "Current results", "youtube": "Next analysis", "overall": "After both sources"},
        },
        "themes": themes, "fields": fields, "distributions": distributions, "focusedIssues": focused,
    }


def render_glassdoor_summary(report):
    """Markdown findings shared by the result notebook and the main README."""
    meta = report["meta"]
    lines = ["## Glassdoor results", "",
             f"**Glassdoor only:** {meta['reviewCount']} reviews, {meta['nonblankFields']} nonblank text fields, and {meta['missingFields']} missing fields. "
             "YouTube analysis and the combined conclusions are the next stages; they are not included here.", "",
             "### Sentiment", "", "Percentages exclude missing text in each field.", "",
             "| Field | Positive | Neutral | Negative | Missing text |", "| --- | ---: | ---: | ---: | ---: |"]
    for field in report["fields"]:
        cells = [f"{field['sentiment'][label]} ({field['sentimentPercentages'][label]:.1f}%)" for label in SENTIMENTS]
        lines.append(f"| {field['title']} | " + " | ".join(cells) + f" | {field['missing']} |")
    lines += ["", "### Themes", "",
              "The counts below use the supplied labels, including your manual pros/cons revisions. "
              "Entry percentages count each theme at most once per field. A field may have multiple themes.", ""]
    for field in report["fields"]:
        cutoff = field["themes"][min(2, len(field["themes"]) - 1)]["count"] if field["themes"] else 0
        leaders = "; ".join(f"**{theme['title']}** — {theme['count']}/{field['available']} entries ({theme['percent']:.1f}%)"
                            for theme in field["themes"] if theme["count"] >= cutoff) or "No stored theme assignments."
        lines += [f"- **{field['title']}:** {leaders}."]
    lines += ["", "### Theme coverage", "",
              "| Field | Nonblank text | With a theme | Without a theme | Coverage | Theme assignments |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for field in report["fields"]:
        coverage = field["coverage"]
        lines.append(f"| {field['title']} | {field['available']} | {coverage['labeled']} | {coverage['unlabeled']} | "
                     f"{coverage['percent']:.1f}% | {field['themeAssignments']} |")
    lines += ["", "**Reading the charts:** sentiment pies show the share of nonblank entries. "
              "Theme pies show the share of all theme assignments, not the percentage of reviews. "
              "Unlabeled text and missing text are reported separately, outside the theme pie.", "",
              "**Interpretation:** pros are predominantly positive and frequently mention pay/benefits. "
              "Cons are predominantly negative; physical strain, scheduling, and politics are the leading stored themes. "
              "Summaries are mostly neutral or positive. Advice sentiment is mixed, and only a small subset of advice has recorded themes. "
              "The low theme coverage for summary and advice limits conclusions from their theme pies."]
    return "\n".join(lines)


def render_glassdoor_readme(report):
    summary = render_glassdoor_summary(report)
    lines = ["# Amazon Glassdoor Review Analysis", "", "Part of **Amazon Externship**.", "",
             "This project examines employee experiences at Amazon fulfillment centers through review text, "
             "theme labels, and sentiment analysis.", "", "## Source and scope", "",
             f"The current findings come from [glassdoor_result.ipynb]({report['meta']['sourceNotebook']}) and "
             f"[the revised Glassdoor CSV](<{report['meta']['sourceCsv']}>). "
             "Pros and cons theme labels include manual adjustments; sentiment labels and scores are the saved Cardiff model results.", ""]
    period = report["meta"]["period"]
    if period:
        lines += [f"The {report['meta']['reviewCount']} public Glassdoor reviews were posted from **{period['start']} to {period['end']}** "
                  f"({', '.join(f'{count} in {year}' for year, count in period['years'].items())}). "
                  "These are posting dates, not collection dates.", ""]
    lines += [summary, "", "## All stored theme counts", "",
              "Counts below are per nonblank text field. They are multi-label assignments, so column totals can exceed the number of entries.", "",
              "| Theme | Pros | Cons | Summary | Advice |", "| --- | ---: | ---: | ---: | ---: |"]
    for theme in report["themes"]:
        counts = [next((row["count"] for row in field["themes"] if row["id"] == theme["id"]), 0) for field in report["fields"]]
        lines.append(f"| {theme['title']} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "## Pie charts", "",
              "The notebook begins with the results summary and eight pie charts: sentiment and theme assignment share for each field. "
              "The same data and colors are used in the website.", "",
              "| Field | Sentiment | Theme assignment share |", "| --- | --- | --- |"]
    for field in report["fields"]:
        sentiment_path = field['charts']['sentiment'].replace('.svg', '.png')
        themes_path = field['charts']['themes'].replace('.svg', '.png')
        lines.append(f"| {field['title']} | [Chart](web/{sentiment_path}) | [Chart](web/{themes_path}) |")
    lines += ["", "## Current limitations", "",
              "- Summary and advice theme labeling is incomplete; their pies summarize recorded assignments only.",
              "- A missing theme can reflect missing text, an unclear/placeholder entry, or no applicable stored label. It is not automatically a model error.",
              "- Sentiment is predicted for a whole field, not independently for every theme. The existing run used the first 512 characters.",
              "- Selected-class scores are model confidence scores, not verified accuracy. This report is not a new human-versus-model accuracy benchmark.",
              "- These public reviews describe the sample; they do not establish causes of turnover or represent all Amazon employees.", "",
              "## Next stages", "", "1. Analyze the YouTube material separately.",
              "2. Compare Glassdoor and YouTube findings, respecting their different sources and units.",
              "3. Write the overall findings and recommendations after both analyses are complete.", "",
              "## Reproduce and view", "", "```sh",
              ".venv-theme/bin/python web/scripts/export_analysis.py --update-readme", "python3 -m http.server 4173 --bind 127.0.0.1 --directory web", "```", "",
              "This rebuilds aggregate website data and the eight chart assets from the revised CSV. "
              "The README is replaced only when `--update-readme` is supplied. No model inference is run.", "",
              "- [Result notebook](src/notebook/glassdoor_result.ipynb): current Glassdoor results, charts, and full tables.",
              "- [Analysis notebook](src/notebook/glassdoor.ipynb): exploratory work, model comparisons, and manual-review tools.",
              "- [Website](web/README.md): frontend preview and Vercel setup.",
              "- [Text engine](src/text_engine/): processing, comparison, evaluation, and reporting helpers.", ""]
    return "\n".join(lines)


def create_glassdoor_pies(report, output_dir):
    """Create eight detailed PNG pies and eight compact SVGs for the website.

    Return (figure, field_id, chart_kind) tuples for inline notebook display.
    The caller should close returned figures after display/export.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    style = {"font.family": "DejaVu Sans", "font.size": 12, "svg.fonttype": "none",
             "axes.spines.top": False, "axes.spines.right": False}
    with matplotlib.rc_context(style):
        for field in report["fields"]:
            for kind in ("sentiment", "themes"):
                if kind == "sentiment":
                    labels = [label.title() for label in SENTIMENTS]
                    values = [field["sentiment"][label] for label in SENTIMENTS]
                    colors = [SENTIMENT_COLORS[label] for label in SENTIMENTS]
                    denominator = field["available"]
                    heading = "Sentiment"
                    subtitle = f"{denominator} nonblank entries · {field['missing']} missing text entries excluded"
                else:
                    labels = [theme["title"] for theme in field["themes"]]
                    values = [theme["count"] for theme in field["themes"]]
                    colors = [theme["color"] for theme in field["themes"]]
                    denominator = field["themeAssignments"]
                    heading = "Theme assignment share"
                    subtitle = (f"{denominator} assignments across {field['coverage']['labeled']} labeled entries · "
                                f"{field['coverage']['unlabeled']} nonblank entries have no theme")
                items = [(label, value, color) for label, value, color in zip(labels, values, colors) if value]
                legend_labels = [f"{textwrap.fill(label, 42)}\n{value} · {100 * value / denominator:.1f}%"
                                 for label, value, color in items]
                height = max(6.2, 1.8 + sum(label.count("\n") + 1 for label in legend_labels) * .205)
                fig, ax = plt.subplots(figsize=(13.5, height), dpi=120)
                fig.patch.set_facecolor("#ffffff")
                fig.subplots_adjust(left=.035, right=.50, top=.84, bottom=.16)
                if items:
                    wedges, _, percentages = ax.pie(
                        [value for _, value, _ in items], colors=[color for _, _, color in items],
                        startangle=90, counterclock=False, pctdistance=.72,
                        autopct=lambda pct: f"{pct:.1f}%" if pct >= 6 else "",
                        textprops={"fontsize": 12, "fontweight": "medium"},
                    )
                    for wedge, text in zip(wedges, percentages):
                        red, green, blue, _ = wedge.get_facecolor()
                        text.set_color("#20352d" if .2126 * red + .7152 * green + .0722 * blue > .61 else "#ffffff")
                    ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(1.07, .5),
                              frameon=False, fontsize=10.5, labelspacing=.85, handlelength=1.2)
                else:
                    ax.text(.5, .5, "No recorded assignments", ha="center", va="center", transform=ax.transAxes)
                ax.set_aspect("equal")
                fig.suptitle(f"Glassdoor · {field['title']}\n{heading}", x=.055, y=.975,
                             ha="left", va="top", fontsize=21, fontweight="medium", color="#23352e")
                fig.text(.055, .065, textwrap.fill(subtitle, 120), fontsize=11, color="#59665d")
                if kind == "themes":
                    fig.text(.055, .025, "Pie percentages use theme assignments, not reviews. Multiple themes per entry are allowed.",
                             fontsize=10, color="#59665d")
                stem = f"{field['id']}-{kind}"
                fig.savefig(output_dir / f"{stem}.png", dpi=140, bbox_inches="tight", facecolor="white")

                compact, compact_ax = plt.subplots(figsize=(4.5, 4.5))
                compact.patch.set_alpha(0)
                compact.subplots_adjust(left=.03, right=.97, top=.97, bottom=.03)
                if items:
                    wedges, _, percentages = compact_ax.pie(
                        [value for _, value, _ in items], colors=[color for _, _, color in items],
                        startangle=90, counterclock=False, pctdistance=.72,
                        autopct=lambda pct: f"{pct:.1f}%" if pct >= 10 else "",
                        textprops={"fontsize": 20, "fontweight": "medium"},
                    )
                    for wedge, text in zip(wedges, percentages):
                        red, green, blue, _ = wedge.get_facecolor()
                        text.set_color("#20352d" if .2126 * red + .7152 * green + .0722 * blue > .61 else "#ffffff")
                else:
                    compact_ax.text(.5, .5, "No assignments", ha="center", va="center", transform=compact_ax.transAxes)
                compact_ax.set_aspect("equal")
                compact.savefig(output_dir / f"{stem}.svg", transparent=True,
                                metadata={"Date": None, "Title": f"Glassdoor {field['title']}: {heading}",
                                          "Description": subtitle})
                plt.close(compact)
                figures.append((fig, field["id"], kind))
    return figures
