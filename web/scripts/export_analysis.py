"""Export aggregate research results for the static website. Never runs models.

From the repository root:
    .venv-theme/bin/python web/scripts/export_analysis.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    "review_pros": "Pros",
    "review_cons": "Cons",
    "summary": "Summary",
    "advice_to_management": "Advice to management",
}
THEMES = {
    "physical_demand": ("Physical demands", "Lifting, standing, physical strain, fatigue, and injury concerns."),
    "management": ("Management", "Leadership, manager support, communication, and how teams are managed."),
    "workplace_politics": ("Workplace politics", "Favoritism, unequal treatment, promotion politics, and retaliation."),
    "bathroom_access": ("Bathroom access", "Restroom access, bathroom breaks, monitoring, and restrictions."),
    "work_pace": ("Work pace", "Productivity targets, quotas, time pressure, and the speed of work."),
    "career_growth": ("Career growth", "Learning, promotion opportunities, and career development."),
    "pay_benefits": ("Pay & benefits", "Pay, wages, insurance, leave benefits, and other compensation."),
    "schedule_flexibility": ("Scheduling", "Shifts, working hours, overtime, and flexibility."),
    "culture_people": ("Culture & people", "Coworkers, teamwork, workplace relationships, and respect."),
}
RATINGS = {
    "rating_overall": "Overall experience",
    "rating_compensation_benefits": "Pay & benefits",
    "rating_work_life": "Work-life balance",
    "rating_senior_leadership": "Senior leadership",
    "rating_career_opportunities": "Career opportunities",
    "rating_culture_values": "Culture & values",
    "rating_diversity_inclusion": "Diversity & inclusion",
}
# These are short editorial descriptions of the exported keyword names, not
# approved topic-to-theme mappings. Match the complete exported names because
# refitting can reuse a topic ID for a completely different group.
TOPIC_TITLES = {
    "review_pros": {
        "0_schedule_flexible_flexible schedule_hours": "Flexible schedules",
        "1_provide_like maternity_maternity_maternity accommodation": "Benefits & accommodation",
        "2_die_career_competitive pay_competitive": "Pay & career opportunities",
        "3_gute_people great_people_nice": "People & coworkers",
        "4_peak_pay good_long_hours": "Pay & peak-season hours",
        "5_lot_lot learn_work lot_learn good": "Learning on the job",
        "6_warehouse_amazon_onboarding_working mistake": "Warehouse & onboarding",
        "7_12_work perks_discount venngo_decent time": "Work perks & discounts",
        "8_easy_simple_handle_weight handle": "Simple tasks",
        "9_associates_assistant_warehouse associate_hands": "Warehouse roles",
        "10_guess good_good money_pretty_pay want": "Earnings",
    },
    "review_cons": {
        "0_heavy_lifting_heavy lifting_lot work": "Heavy lifting",
        "1_opportunities_hiring_poor_growth": "Hiring & career growth",
        "2_break_time_break time_shift": "Breaks & shift time",
        "3_level_skills_ground_giving": "Skills & opportunities",
        "4_noise_little_write ups_patterns": "Noise & write-ups",
        "5_cons_allow_human_copy response": "Mixed workplace concerns",
        "6_season_workload_peak_long shifts": "Peak-season workload",
        "7_politics_internal_internal politics_advance": "Internal politics",
        "8_trabajo_fines semana_fines_se": "Spanish-language work & weekend comments",
        "9_leadership_unhealthy_favoritism_culture": "Leadership & favoritism",
        "10_warehouse_moved_lot_building": "Moving around the warehouse",
    },
    "summary": {
        "0_pay_pay good_decent pay_rate": "Pay",
        "1_meh_rating mco1_ok amzn_ok": "Brief neutral comments",
        "2_warehouse_associate_warehouse associate_amazon warehouse": "Warehouse roles",
        "3_amazing_good experience_experience_amazing amazing": "Positive experiences",
        "4_job hard_hard_hard work_demanding": "Demanding work",
        "5_place work_place_place starters_loved": "Workplace impressions",
        "6_satisfied_okay decent_good satisfied_good okay": "Satisfaction",
        "7_amazon amazon_pretty good_pretty_good working": "General Amazon comments",
        "8_worst_terrible_american_shop": "Negative experiences",
        "9_bad_good great_ideal_worth": "Mixed evaluations",
        "10_benefits_great benefits_good benefits_awesome": "Benefits",
        "11_place good_good place_learn good_learn": "A place to learn",
    },
    "advice_to_management": {
        "0_associates_zu_managers_hr": "Managers, HR & associates",
        "1_employee_programs_day_balance": "Employee programs & balance",
        "2_know_hiring_don_way": "Hiring & mixed suggestions",
    },
}


def read_csv(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def comparison_rows(notebook):
    """Read the complete saved separate-model table, rather than the older cache."""
    cells = [cell for cell in notebook["cells"]
             if "independent_result = compare_theme_models_by_column(" in "".join(cell.get("source", []))]
    if len(cells) != 1 or cells[0].get("execution_count") is None:
        raise ValueError("Execute the independent-column comparison before exporting.")
    rows = []
    pattern = re.compile(
        r"^\s*\d+\s+(review_pros|review_cons|summary|advice_to_management)\s+"
        r"(zero_shot|bertopic_mapped)\s+(\w+)\s+(\d+)\s+([\d.]+)\s*$"
    )
    for output in cells[0].get("outputs", []):
        plain = output.get("data", {}).get("text/plain", [])
        text = plain if isinstance(plain, str) else "".join(plain)
        for line in text.splitlines():
            match = pattern.match(line)
            if match:
                field, method, theme, count, pct = match.groups()
                rows.append({"field": field, "method": method, "theme": theme,
                             "count": int(count), "percent": float(pct)})
    expected = {(field, method, theme) for field in FIELDS
                for method in ("zero_shot", "bertopic_mapped") for theme in THEMES}
    if len(rows) != len(expected) or {(r["field"], r["method"], r["theme"]) for r in rows} != expected:
        raise ValueError("The saved independent comparison is incomplete or duplicated.")
    return rows


def export():
    raw = read_csv("data/raw/glass_reviews.csv")
    processed = read_csv("data/processed/glassdoor_data_sentiment_with_theme.csv")
    if len(raw) != len(processed):
        raise ValueError("Raw and processed review counts differ.")
    for original, enriched in zip(raw, processed):
        if original[next(iter(original))] != enriched["review_id"]:
            raise ValueError("Review identities or order changed; regenerate the analysis first.")
        if any(original[field] != enriched[field] for field in FIELDS):
            raise ValueError("Processed review text differs from the original source.")

    sys.path.insert(0, str(ROOT / "src"))
    import nltk
    nltk.data.path.insert(0, str(ROOT / ".cache" / "nltk"))
    from text_engine import TextAnalysisEngine
    engine = TextAnalysisEngine(min_hits=1)

    notebook = json.loads((ROOT / "src/notebook/glassdoor.ipynb").read_text())
    distributions = comparison_rows(notebook)
    fields = []
    focused = {theme: {"fields": 0, "reviews": set()} for theme in ("bathroom_access", "workplace_politics")}
    for field, title in FIELDS.items():
        valid = [row for row in raw if row[field].strip()]
        counts = Counter()
        for index, row in enumerate(raw):
            if not row[field].strip():
                continue
            labels = engine.extract_themes(row[field])
            counts.update(labels)
            for label in labels:
                if label in focused:
                    focused[label]["fields"] += 1
                    focused[label]["reviews"].add(index)
        for theme in THEMES:
            distributions.append({"field": field, "method": "keyword", "theme": theme,
                                  "count": counts[theme], "percent": round(100 * counts[theme] / len(valid), 1) if valid else 0})
        labels = Counter(row[field + "_sentiment_label"] for row in processed)
        if set(labels) - {"positive", "neutral", "negative", "EMPTY"}:
            raise ValueError(f"Unknown sentiment labels in {field}.")
        if labels["EMPTY"] != len(raw) - len(valid):
            raise ValueError(f"Sentiment missing-data count does not match {field}.")
        sentiments = {label: labels[label] for label in ("positive", "neutral", "negative")}
        topic_counts = Counter()
        for row in processed:
            topic_counts.update(set(json.loads(row[field + "_themes"])))
        topics = []
        for name, count in topic_counts.most_common():
            topic_id = int(name.split("_", 1)[0])
            keywords = list(dict.fromkeys(name.split("_")[1:]))
            topics.append({"id": topic_id, "title": TOPIC_TITLES[field].get(name, " · ".join(keywords[:3])),
                           "keywords": keywords, "originalName": name, "count": count})
        fields.append({"id": field, "title": title, "available": len(valid),
                       "missing": len(raw) - len(valid), "sentiment": sentiments,
                       "topics": topics})

    for row in distributions:
        total = next(f["available"] for f in fields if f["id"] == row["field"])
        if row["theme"] not in THEMES or not 0 <= row["count"] <= total:
            raise ValueError(f"Invalid distribution: {row}")
        if abs(row["percent"] - round(row["count"] * 100 / total, 1)) > .01:
            raise ValueError(f"Inconsistent percentage: {row}")

    dates = [datetime.fromisoformat(row["rating_date"].replace("Z", "+00:00")).date() for row in raw]
    ratings = []
    for column, title in RATINGS.items():
        values = [int(float(row[column])) for row in raw if row[column].strip() and 1 <= float(row[column]) <= 5]
        counts = Counter(values)
        ratings.append({"id": column, "title": title, "available": len(values),
                        "missing": len(raw) - len(values), "mean": round(sum(values) / len(values), 2),
                        "counts": [counts[star] for star in range(1, 6)]})

    result = {
        "meta": {
            "title": "Amazon Glassdoor Review Analysis", "reviewCount": len(raw),
            "period": {"start": min(dates).isoformat(), "end": max(dates).isoformat(),
                       "years": dict(sorted(Counter(str(d.year) for d in dates).items()))},
            "sources": ["Public Glassdoor reviews", "YouTube warehouse experience videos"],
            "chartScope": "Glassdoor", "topicModelScope": "independent_by_column",
            "sentimentModel": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
            "zeroShotModel": "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
            "embeddingModel": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "thresholds": {"zeroShot": .5, "topic": .1, "mapping": .35},
            "sentimentCharacterLimit": 512, "topicMappingStatus": "provisional",
            "sourceFiles": ["data/raw/glass_reviews.csv", "data/processed/glassdoor_data_sentiment_with_theme.csv", "src/notebook/glassdoor.ipynb"],
            "sourceHashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                             ("data/raw/glass_reviews.csv", "data/processed/glassdoor_data_sentiment_with_theme.csv")},
            "notes": ["Only aggregate results are included; individual review records are not published.",
                      "Topic names are editorial descriptions of automatic keyword groups, not approved theme mappings.",
                      "Dates describe when reviews were posted, not when they were collected."]
        },
        "themes": [{"id": key, "title": value[0], "description": value[1]} for key, value in THEMES.items()],
        "fields": fields, "distributions": distributions, "ratings": ratings,
        "focusedIssues": {key: {"fieldCount": value["fields"], "reviewCount": len(value["reviews"])}
                          for key, value in focused.items()},
    }
    destination = ROOT / "web/data/analysis.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Exported {len(fields)} fields, {len(distributions)} distribution rows, and {len(ratings)} rating categories to {destination}")
    print(f"Review dates: {min(dates)} – {max(dates)}; {dict(Counter(d.year for d in dates))}")
    for field in fields:
        print(f"{field['id']}: {field['sentiment']}; {field['missing']} missing; {len(field['topics'])} selected topic groups")


if __name__ == "__main__":
    export()
