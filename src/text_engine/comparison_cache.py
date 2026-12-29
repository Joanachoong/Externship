"""Reuse validated comparison tables without loading transformer models.

The cache stores JSON tables and metadata, not executable pickle files or fitted
BERTopic objects. Existing exports in .cache/theme_comparison are supported.
"""

import inspect
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter


TABLES = ("predictions", "topics", "topic_alignment", "theme_distribution",
          "coverage", "agreement", "gold_metrics")


class ComparisonCacheError(ValueError):
    """The saved result cannot safely be used for the requested comparison."""


def _request(df, kwargs):
    from .model_comparison import compare_theme_models, prepare_documents
    from .theme_config import THEME_DESCRIPTIONS

    bound = inspect.signature(compare_theme_models).bind(df, **kwargs)
    bound.apply_defaults()
    settings = dict(bound.arguments)
    settings.pop("df")
    settings["columns"] = tuple(settings["columns"])
    settings["themes"] = THEME_DESCRIPTIONS if settings["themes"] is None else settings["themes"]
    documents = prepare_documents(df, settings["columns"])
    return documents, settings


def save_theme_comparison(result, directory):
    """Persist tables with integrity hashes; publish metadata after the tables."""
    import pandas as pd

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    hashes, schemas = {}, {}
    for name in TABLES:
        table = result[name]
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"{name} must be a DataFrame")
        content = table.to_json(orient="records", indent=2, force_ascii=False)
        destination = directory / f"{name}.json"
        temporary = directory / f".{name}.json.tmp"
        temporary.write_text(content)
        temporary.replace(destination)
        hashes[name] = sha256(content.encode()).hexdigest()
        schemas[name] = table.columns.tolist()
        # Retain the project's convenient CSV exports as well as exact JSON lists.
        table.to_csv(directory / f"{name}.csv", index=False)
    metadata = dict(result["metadata"], cache_format_version=1,
                    cache_table_hashes=hashes, cache_table_columns=schemas)
    temporary = directory / ".metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(directory / "metadata.json")


def load_theme_comparison(df, directory, **kwargs):
    """Load matching tables; reject different texts, models, or discovery settings.

    Thresholds, topic mappings, and reference labels can be updated from saved
    full scores. Package versions remain the original run's provenance rather
    than being represented as a fresh run in the current environment.
    """
    start = perf_counter()
    import pandas as pd
    from .model_comparison import evaluate_predictions, rethreshold_comparison

    documents, settings = _request(df, kwargs)
    directory = Path(directory)
    try:
        metadata = json.loads((directory / "metadata.json").read_text())
        result = {}
        for name in TABLES:
            content = (directory / f"{name}.json").read_text()
            expected = metadata.get("cache_table_hashes", {}).get(name)
            if expected and sha256(content.encode()).hexdigest() != expected:
                raise ComparisonCacheError(f"Cached table {name} changed or is incomplete.")
            records = json.loads(content)
            if not isinstance(records, list):
                raise ComparisonCacheError(f"Invalid {name} table.")
            result[name] = pd.DataFrame(records, columns=metadata.get("cache_table_columns", {}).get(name))
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise ComparisonCacheError(f"Saved comparison is missing or unreadable in {directory}.") from exc

    expected_hash = sha256(documents[["document_id", "text"]].to_json().encode()).hexdigest()
    if metadata.get("input_sha256") != expected_hash:
        raise ComparisonCacheError("Review text, field selection, or input row order changed.")
    identity = ["document_id", "row_position", "review_id", "column", "text"]
    try:
        pd.testing.assert_frame_equal(documents[identity], result["predictions"][identity], check_dtype=False)
    except (AssertionError, KeyError) as exc:
        raise ComparisonCacheError("Cached review identities or texts do not match the current input.") from exc

    for key, metadata_key in (("zero_model", "zero_model"), ("embedding_model", "embedding_model"),
                              ("themes", "themes"), ("min_topic_size", "min_topic_size"),
                              ("cluster_selection_method", "cluster_selection_method"),
                              ("seed", "seed"), ("device", "zero_device"),
                              ("embedding_device", "embedding_device")):
        if settings[key] != metadata.get(metadata_key):
            raise ComparisonCacheError(f"Requested {key} differs from the saved run.")

    # JSON object keys are strings. Restore the integer topic keys used by the API.
    metadata["topic_mapping"] = {int(k): v for k, v in metadata.get("topic_mapping", {}).items()}
    if "bertopic_scores" in result["predictions"]:
        result["predictions"]["bertopic_scores"] = [
            {int(key): value for key, value in scores.items()}
            for scores in result["predictions"].bertopic_scores
        ]
    result.update(metadata=metadata, topic_model=None)
    requested_mapping = settings["topic_mapping"]
    thresholds_changed = any(settings[key] != metadata.get(key) for key in
                             ("zero_threshold", "topic_threshold", "mapping_threshold"))
    mapping_changed = (requested_mapping is not None and requested_mapping != metadata["topic_mapping"])
    mapping_changed |= (requested_mapping is None and metadata.get("mapping_status") != "provisional_embedding_mapping")
    if thresholds_changed or mapping_changed:
        result = rethreshold_comparison(
            result, zero_threshold=settings["zero_threshold"],
            topic_threshold=settings["topic_threshold"], mapping_threshold=settings["mapping_threshold"],
            topic_mapping=requested_mapping, gold=settings["gold"],
        )
    else:
        # Reevaluate current annotations, never reuse scores for a previous gold set.
        result["gold_metrics"] = evaluate_predictions(result["predictions"], settings["gold"] or {}, settings["themes"])
        result["metadata"]["accuracy_status"] = "human_annotations_supplied" if settings["gold"] else "not_measured"
    result["metadata"].update(cache_status="loaded", cache_directory=str(directory),
                              cache_load_seconds=perf_counter() - start,
                              fitted_model_available=False)
    return result


def cached_compare_theme_models(df, *, cache_dir, recompute=False, **kwargs):
    """Load saved predictions by default; inference requires recompute=True.

    This deliberately fails clearly on a cache miss rather than unexpectedly
    starting downloads or minutes of model computation in an evaluation cell.
    """
    if not recompute:
        try:
            result = load_theme_comparison(df, cache_dir, **kwargs)
        except ComparisonCacheError as exc:
            raise ComparisonCacheError(
                f"{exc} Set recompute=True once to generate a fresh result, "
                "or run the Human evaluation sampling cell directly to label reviews."
            ) from exc
        print(f"Loaded {len(result['predictions'])} matching fields from saved results "
              f"in {result['metadata']['cache_load_seconds']:.3f}s. No models were loaded.", flush=True)
        return result

    from .model_comparison import compare_theme_models
    print("Recompute requested: running the full comparison and saving its results.", flush=True)
    result = compare_theme_models(df, **kwargs)
    save_theme_comparison(result, cache_dir)
    result["metadata"].update(cache_status="computed", cache_directory=str(cache_dir), fitted_model_available=True)
    return result
