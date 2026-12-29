"""Blind review sampling and human-versus-model comparisons without inference.

Human labels use original review IDs and field names, never DataFrame positions.
Unreviewed values (None), reviewed empty theme sets ([]), and missing text are
different states. BERTopic is scored only when mapped predictions are supplied;
raw discovered topic IDs are retained for inspection but are not theme labels.
"""

from html import escape

FIELDS = ("review_pros", "review_cons", "summary", "advice_to_management")
SENTIMENTS = ("positive", "neutral", "negative")
DEFERRED_SENTIMENTS = ("mixed", "unsure")


def sample_reviews(reviews, n=20, seed=42):
    """Select whole reviews uniformly and keep all four original text fields."""
    missing = {"review_id", *FIELDS} - set(reviews.columns)
    if missing:
        raise ValueError(f"Missing sample columns: {sorted(missing)}")
    if reviews.review_id.isna().any() or reviews.review_id.astype(str).duplicated().any():
        raise ValueError("Review IDs must be present and unique.")
    if not 1 <= n <= len(reviews):
        raise ValueError("Sample size must be between one and the review count.")
    return reviews.sample(n=n, random_state=seed)[["review_id", *FIELDS]].reset_index(drop=True).copy()


def _text(value):
    import pandas as pd
    return "" if pd.isna(value) else str(value)


def render_review_sample(sample):
    """Return full, escaped review text in a notebook-scoped HTML table."""
    headers = ["Sample / review ID", "Pros", "Cons", "Summary", "Advice to management"]
    rows = []
    for number, (_, row) in enumerate(sample.iterrows(), 1):
        cells = [f"<th scope='row'>{number:02d}<br><strong>ID {escape(str(row.review_id))}</strong></th>"]
        for field in FIELDS:
            value = _text(row[field])
            content = escape(value).replace("\n", "<br>") if value.strip() else "<em>No text provided</em>"
            cells.append(f"<td>{content}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return """<style>
    .human-evaluation-sample {overflow-x:auto; margin:16px 0 24px;}
    .human-evaluation-sample table {border-collapse:collapse; width:100%; min-width:1050px; table-layout:fixed; font-size:14px; line-height:1.65; text-align:left;}
    .human-evaluation-sample th,.human-evaluation-sample td {padding:16px; border:1px solid #b8b8b8; vertical-align:top; white-space:normal; overflow-wrap:anywhere; text-align:left;}
    .human-evaluation-sample th:first-child {width:100px; font-weight:400;}
    .human-evaluation-sample thead th {font-weight:600;}
    .human-evaluation-sample em {opacity:.7;}
    </style><div class='human-evaluation-sample'><table>
    <caption>Random review sample · original text · model labels hidden</caption>
    <thead><tr>""" + "".join(f"<th scope='col'>{h}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"


def _prediction_lookup(frame):
    if frame is None:
        return {}
    required = {"review_id", "column", "text"}
    if required - set(frame.columns):
        raise ValueError("Semantic predictions need review_id, column, and text.")
    lookup = {}
    for row in frame.to_dict("records"):
        key = (str(row["review_id"]), row["column"])
        if key in lookup:
            raise ValueError(f"Duplicate semantic prediction for {key}")
        lookup[key] = row
    return lookup


def compare_annotations(sample, annotations, model_reviews, *, themes,
                        semantic_predictions=None, keyword_predictor=None):
    """Compare only explicitly reviewed fields with source-matched predictions.

    annotations = {review_id: {field: {'sentiment': label_or_None,
                                      'themes': list_or_None,
                                      'notes': optional_string}}}
    'mixed' and 'unsure' sentiments are recorded separately and excluded from
    three-class metrics. Theme metrics use the supplied fixed taxonomy only.
    """
    import pandas as pd
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    sample = sample.copy()
    sample["review_id"] = sample.review_id.astype(str)
    if sample.review_id.duplicated().any():
        raise ValueError("The evaluation sample contains duplicate review IDs.")
    reference = sample.set_index("review_id")
    normalized = {}
    for review_id, fields in annotations.items():
        key = str(review_id)
        if key in normalized:
            raise ValueError(f"Duplicate annotation ID after normalization: {key}")
        if key not in reference.index:
            raise ValueError(f"Review {key} is not in the fixed sample.")
        if not isinstance(fields, dict) or set(fields) - set(FIELDS):
            raise ValueError(f"Use only the four review field names for review {key}.")
        normalized[key] = fields

    models = model_reviews.copy()
    models["review_id"] = models.review_id.astype(str)
    if models.review_id.duplicated().any():
        raise ValueError("Model export has duplicate review IDs.")
    models = models.set_index("review_id")
    for review_id, row in reference.iterrows():
        if review_id not in models.index:
            raise ValueError(f"Model results are missing review {review_id}.")
        for field in FIELDS:
            if _text(row[field]) != _text(models.loc[review_id, field]):
                raise ValueError(f"Model text does not match sampled review {review_id}, {field}.")
    semantics = _prediction_lookup(semantic_predictions)
    theme_ids = list(themes)
    theme_set = set(theme_ids)
    sentiment_rows, theme_rows, deferred, notes = [], [], [], []

    for review_id, fields in normalized.items():
        for field, annotation in fields.items():
            if not isinstance(annotation, dict) or set(annotation) - {"sentiment", "themes", "notes"}:
                raise ValueError(f"Invalid annotation structure for {review_id}, {field}.")
            sentiment = annotation.get("sentiment")
            gold_themes = annotation.get("themes")
            note = annotation.get("notes", "")
            original = _text(reference.loc[review_id, field])
            if not original.strip():
                if sentiment is not None or gold_themes is not None:
                    raise ValueError(f"Review {review_id}, {field} has no text; leave both labels as None.")
                continue
            base = {"review_id": review_id, "column": field, "text": original}
            if note:
                notes.append({**base, "notes": note})
            if sentiment is not None:
                if sentiment not in SENTIMENTS + DEFERRED_SENTIMENTS:
                    raise ValueError(f"Invalid sentiment {sentiment!r}; use positive, neutral, negative, mixed, or unsure.")
                if sentiment in DEFERRED_SENTIMENTS:
                    deferred.append({**base, "human_sentiment": sentiment, "reason": "Outside the model's three-class vocabulary"})
                else:
                    model_label = models.loc[review_id, f"{field}_sentiment_label"]
                    if model_label not in SENTIMENTS:
                        raise ValueError(f"Missing/invalid model sentiment for {review_id}, {field}.")
                    sentiment_rows.append({**base, "human_sentiment": sentiment,
                                           "model_sentiment": model_label,
                                           "model_score": models.loc[review_id, f"{field}_sentiment_score"],
                                           "match": sentiment == model_label})
            if gold_themes is None:
                continue
            if not isinstance(gold_themes, list) or any(not isinstance(label, str) for label in gold_themes):
                raise ValueError("Theme annotations must be lists; use [] for reviewed text with no applicable theme.")
            if set(gold_themes) - theme_set:
                raise ValueError(f"Unknown theme IDs: {sorted(set(gold_themes) - theme_set)}. Record new topics in notes.")
            gold = set(gold_themes)
            predictions = {}
            if keyword_predictor is not None:
                predictions["keyword"] = keyword_predictor(original)
            semantic = semantics.get((review_id, field))
            if semantic_predictions is not None and semantic is None:
                raise ValueError(f"Semantic predictions are missing review {review_id}, {field}.")
            if semantic is not None:
                if " ".join(_text(semantic["text"]).split()) != " ".join(original.split()):
                    raise ValueError(f"Semantic text mismatch for {review_id}, {field}.")
                for method, column in (("zero_shot", "zero_shot_labels"), ("bertopic_mapped", "bertopic_theme_labels")):
                    if column in semantic:
                        predictions[method] = semantic[column]
            for method, labels in predictions.items():
                if not isinstance(labels, list) or set(labels) - theme_set:
                    raise ValueError(f"Invalid {method} prediction for {review_id}, {field}.")
                predicted = set(labels)
                theme_rows.append({**base, "method": method, "human_themes": sorted(gold),
                                   "model_themes": sorted(predicted), "missed_themes": sorted(gold - predicted),
                                   "extra_themes": sorted(predicted - gold), "exact_match": gold == predicted})

    sentiment_df = pd.DataFrame(sentiment_rows, columns=["review_id", "column", "text", "human_sentiment", "model_sentiment", "model_score", "match"])
    theme_df = pd.DataFrame(theme_rows, columns=["review_id", "column", "text", "method", "human_themes", "model_themes", "missed_themes", "extra_themes", "exact_match"])
    sentiment_summary, sentiment_classes, theme_summary, theme_classes, confusion = [], [], [], [], []
    groups = [("all_fields", None)] + [(field, field) for field in FIELDS]
    for group, field in groups:
        subset = sentiment_df if field is None else sentiment_df[sentiment_df.column == field]
        if not subset.empty:
            truth, predicted = subset.human_sentiment, subset.model_sentiment
            precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=list(SENTIMENTS), zero_division=0)
            sentiment_summary.append({"column": group, "n_fields": len(subset), "n_reviews": subset.review_id.nunique(),
                                      "accuracy": accuracy_score(truth, predicted), "macro_f1": float(f1.mean())})
            for label, p, r, f, n in zip(SENTIMENTS, precision, recall, f1, support):
                sentiment_classes.append({"column": group, "sentiment": label, "precision": p, "recall": r, "f1": f, "support": int(n)})
            for label in SENTIMENTS:
                for prediction in SENTIMENTS:
                    confusion.append({"column": group, "human": label, "model": prediction,
                                      "count": int(((truth == label) & (predicted == prediction)).sum())})
        subset = theme_df if field is None else theme_df[theme_df.column == field]
        for method, method_rows in subset.groupby("method"):
            truth = [[int(theme in labels) for theme in theme_ids] for labels in method_rows.human_themes]
            predicted = [[int(theme in labels) for theme in theme_ids] for labels in method_rows.model_themes]
            result = {"column": group, "method": method, "n_fields": len(method_rows),
                      "n_reviews": method_rows.review_id.nunique(), "exact_set_accuracy": float(method_rows.exact_match.mean())}
            for average in ("micro", "macro"):
                p, r, f, _ = precision_recall_fscore_support(truth, predicted, average=average, zero_division=0)
                result.update({f"{average}_precision": p, f"{average}_recall": r, f"{average}_f1": f})
            theme_summary.append(result)
            precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, average=None, zero_division=0)
            for label, p, r, f, n in zip(theme_ids, precision, recall, f1, support):
                theme_classes.append({"column": group, "method": method, "theme": label,
                                      "precision": p, "recall": r, "f1": f, "support": int(n)})
    return {
        "sentiment_comparison": sentiment_df,
        "sentiment_disagreements": sentiment_df[~sentiment_df["match"].astype(bool)].copy(),
        "sentiment_summary": pd.DataFrame(sentiment_summary),
        "sentiment_per_class": pd.DataFrame(sentiment_classes),
        "sentiment_confusion": pd.DataFrame(confusion),
        "sentiment_deferred": pd.DataFrame(deferred),
        "theme_comparison": theme_df,
        "theme_disagreements": theme_df[~theme_df["exact_match"].astype(bool)].copy(),
        "theme_summary": pd.DataFrame(theme_summary),
        "theme_per_label": pd.DataFrame(theme_classes),
        "notes": pd.DataFrame(notes),
    }


def fill_missing_themes(predictions, *, theme_names, review_labels=None, field_labels=None):
    """Add a separate manual fallback layer without changing model predictions.

    review_labels contains review-level submissions. These can fill an empty
    field's theme assignment provisionally, but require field confirmation and
    are never evaluation gold. field_labels uses the field-scoped annotation
    format accepted by compare_annotations. A reviewed [] is a valid decision
    that no predefined theme applies, not an unreviewed field.
    """
    import pandas as pd

    _prediction_lookup(predictions)  # Reject duplicate identities/missing columns.
    required = {"zero_shot_labels", "bertopic_labels", "bertopic_theme_labels"}
    if required - set(predictions.columns):
        raise ValueError("Both original methods' labels are required for the gap report.")
    theme_names = set(theme_names)
    review_labels = {str(key): value for key, value in (review_labels or {}).items()}
    field_labels = {str(key): value for key, value in (field_labels or {}).items()}
    known_ids = set(predictions.review_id.astype(str))
    if (set(review_labels) | set(field_labels)) - known_ids:
        raise ValueError("Manual submissions contain review IDs absent from the predictions.")
    if predictions.empty:
        return {"predictions_with_manual": predictions.copy(), "summary": pd.DataFrame(),
                "manual_label_queue": predictions.copy(), "field_confirmation_queue": predictions.copy()}

    def checked(labels):
        if not isinstance(labels, list) or any(not isinstance(label, str) for label in labels):
            raise ValueError("Manual themes must be a list of theme IDs.")
        if set(labels) - theme_names:
            raise ValueError(f"Unknown manual themes: {sorted(set(labels) - theme_names)}")
        return sorted(set(labels))

    additions = []
    for row in predictions.to_dict("records"):
        if not _text(row["text"]).strip():
            raise ValueError("Missing/blank text must not enter the manual theme queue.")
        review_id, column = str(row["review_id"]), row["column"]
        annotation = field_labels.get(review_id, {}).get(column, {})
        manual = annotation.get("themes")
        source = "manual_field" if manual is not None else None
        if manual is None:
            manual = review_labels.get(review_id, {}).get("themes")
            if manual is not None:
                source = "manual_review_fallback"
        if manual is not None:
            manual = checked(manual)
        zero = checked(row["zero_shot_labels"])
        mapped = checked(row["bertopic_theme_labels"])
        zero_missing, bert_missing = not zero, not mapped
        used = manual is not None and (zero_missing or bert_missing)
        zero_source = "model" if zero else source or "needs_manual_label"
        bert_source = "model" if mapped else source or "needs_manual_label"
        additions.append({
            "zero_shot_unlabeled": zero_missing,
            "bertopic_no_discovered_topic": not row["bertopic_labels"],
            "bertopic_no_mapped_theme": bert_missing,
            "bertopic_mapping_gap": bool(row["bertopic_labels"]) and bert_missing,
            "zero_shot_labels_with_manual": list(manual) if zero_missing and manual is not None else list(row["zero_shot_labels"]),
            "bertopic_themes_with_manual": list(manual) if bert_missing and manual is not None else list(row["bertopic_theme_labels"]),
            "zero_shot_label_source": zero_source,
            "bertopic_label_source": bert_source,
            "manual_labels_used": list(manual) if used else None,
            "manual_applied": used,
            "needs_field_confirmation": used and source == "manual_review_fallback",
            "requires_new_manual_label": "needs_manual_label" in (zero_source, bert_source),
        })
    enriched = predictions.copy()
    for name in additions[0] if additions else []:
        enriched[name] = [row[name] for row in additions]
    summary_rows = []
    for column, rows in enriched.groupby("column", sort=False):
        summary_rows.append({
            "column": column, "nonblank_fields": len(rows),
            "zero_shot_unlabeled": int(rows.zero_shot_unlabeled.sum()),
            "bertopic_no_discovered_topic": int(rows.bertopic_no_discovered_topic.sum()),
            "bertopic_no_mapped_theme": int(rows.bertopic_no_mapped_theme.sum()),
            "both_no_theme": int((rows.zero_shot_unlabeled & rows.bertopic_no_mapped_theme).sum()),
            "manual_fallback_fields": int(rows.manual_applied.sum()),
            "still_need_new_manual_label": int(rows.requires_new_manual_label.sum()),
        })
    queue = enriched[enriched.requires_new_manual_label].copy()
    confirmations = enriched[enriched.needs_field_confirmation].copy()
    return {"predictions_with_manual": enriched, "summary": pd.DataFrame(summary_rows),
            "manual_label_queue": queue, "field_confirmation_queue": confirmations}
