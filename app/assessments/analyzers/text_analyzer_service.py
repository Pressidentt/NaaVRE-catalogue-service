#!/usr/bin/env python3
"""
Local Text Dataset Technical AI-Readiness Analyzer
==================================================

PURPOSE
-------
Reusable Django/backend service for analyzing local .txt, .json, or .jsonl
datasets. It performs no network requests and uses only the Python standard
library.

INPUT
-----
- train_file: local .txt, .json, or .jsonl file
- output_path: JSON report destination
- JSON/JSONL records contain a configurable text field; dotted paths supported

OUTPUT
------
analyze_text_dataset(...) writes the report to output_path and returns the same
JSON-serializable dictionary.

DJANGO USAGE
------------
    report = analyze_text_dataset(
        train_file=uploaded_file_path,
        output_path=result_path,
        dataset_name="dataset_123",
        text_field="text",
        max_texts=3000,
    )

Tokenization is offline whitespace tokenization, so token counts are approximate
and not identical to DistilGPT2 BPE counts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence



@dataclass(frozen=True)
class SourceRecord:
    """One source record before non-empty filtering."""

    text: str | None
    malformed: bool = False


@dataclass(frozen=True)
class CollectionResult:
    texts: list[str]
    raw_records_visited: int
    empty_records: int
    malformed_records: int
    complete_split_scanned: bool


@dataclass(frozen=True)
class NearDuplicateResult:
    duplicate_records: int
    rate: float
    candidate_pairs_compared: int




def normalize_text(text: str) -> str:
    """Normalize text for exact- and near-duplicate comparisons."""

    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())








def decode_utf8_with_replacement(path: Path) -> str:
    """Decode local input without aborting on invalid UTF-8 bytes."""

    return path.read_bytes().decode("utf-8", errors="replace")


def _nested_field(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def extract_text_from_json_value(
    value: Any,
    text_field: str = "text",
) -> SourceRecord:
    if not isinstance(value, dict):
        return SourceRecord(text=None, malformed=True)
    extracted = _nested_field(value, text_field)
    if not isinstance(extracted, str):
        return SourceRecord(text=None, malformed=True)
    return SourceRecord(text=extracted)


def iter_local_records(path: Path, text_field: str = "text") -> Iterator[SourceRecord]:
    suffix = path.suffix.lower()
    decoded = decode_utf8_with_replacement(path)

    if suffix == ".txt":
        for line in decoded.splitlines():
            yield SourceRecord(text=line)
        return

    if suffix == ".jsonl":
        for line in decoded.splitlines():
            if not line.strip():
                yield SourceRecord(text="")
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                yield SourceRecord(text=None, malformed=True)
                continue
            yield extract_text_from_json_value(value, text_field)
        return

    if suffix == ".json":
        try:
            value = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON file: {path}") from exc

        if isinstance(value, list):
            for item in value:
                yield extract_text_from_json_value(item, text_field)
            return

        if isinstance(value, dict):
            if isinstance(value.get("data"), list):
                for item in value["data"]:
                    yield extract_text_from_json_value(item, text_field)
                return
            yield extract_text_from_json_value(value, text_field)
            return

        raise ValueError("A .json file must contain an object or a list of objects.")

    raise ValueError("Local file must use .txt, .json, or .jsonl.")




def collect_training_sample(
    records: Iterable[SourceRecord],
    limit: int,
) -> CollectionResult:
    """
    Collect the first `limit` non-empty texts, matching the current trainer.

    Empty and malformed records encountered before the limit is reached are
    still counted. With limit=0, the complete source iterator is scanned.
    """

    texts: list[str] = []
    raw_records_visited = 0
    empty_records = 0
    malformed_records = 0
    iterator = iter(records)
    complete_split_scanned = False

    while limit == 0 or len(texts) < limit:
        try:
            record = next(iterator)
        except StopIteration:
            complete_split_scanned = True
            break

        raw_records_visited += 1
        if record.malformed:
            malformed_records += 1
            continue

        if not isinstance(record.text, str) or not record.text.strip():
            empty_records += 1
            continue

        texts.append(record.text.strip())

    if limit > 0 and len(texts) >= limit:
        # One-record look-ahead tells us whether the source was exhausted.
        try:
            next(iterator)
        except StopIteration:
            complete_split_scanned = True

    if not texts:
        raise ValueError("No non-empty text records were found.")

    return CollectionResult(
        texts=texts,
        raw_records_visited=raw_records_visited,
        empty_records=empty_records,
        malformed_records=malformed_records,
        complete_split_scanned=complete_split_scanned,
    )


def percentage(count: int | float, denominator: int | float) -> float:
    return 0.0 if denominator == 0 else float(count) / float(denominator) * 100.0


def percentile(sorted_values: Sequence[int | float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])

    fraction = position - lower
    return float(
        sorted_values[lower]
        + (sorted_values[upper] - sorted_values[lower]) * fraction
    )


def descriptive_statistics(values: Sequence[int | float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}

    sorted_values = sorted(values)
    return {
        "count": len(values),
        "minimum": float(sorted_values[0]),
        "p05": percentile(sorted_values, 0.05),
        "p25": percentile(sorted_values, 0.25),
        "median": float(statistics.median(sorted_values)),
        "mean": float(statistics.fmean(sorted_values)),
        "p75": percentile(sorted_values, 0.75),
        "p95": percentile(sorted_values, 0.95),
        "p99": percentile(sorted_values, 0.99),
        "maximum": float(sorted_values[-1]),
        "population_standard_deviation": float(statistics.pstdev(sorted_values)),
    }


def exact_duplicate_metrics(texts: Sequence[str]) -> dict[str, int | float]:
    normalized = [normalize_text(text) for text in texts]
    unique_count = len(set(normalized))
    duplicate_records = len(normalized) - unique_count
    return {
        "normalization": "Unicode NFKC, case-folding, collapsed whitespace",
        "unique_records": unique_count,
        "duplicate_records": duplicate_records,
        "duplicate_record_rate_percent": percentage(duplicate_records, len(texts)),
    }


def word_shingles(normalized_text: str, width: int = 3) -> list[str]:
    words = normalized_text.split()
    if not words:
        return []
    if len(words) < width:
        return words
    return [" ".join(words[index : index + width]) for index in range(len(words) - width + 1)]


def simhash64(normalized_text: str) -> int:
    """Compute a deterministic 64-bit SimHash over word trigrams."""

    features = Counter(word_shingles(normalized_text, width=3))
    if not features:
        return 0

    vector = [0] * 64
    for feature, weight in features.items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, byteorder="big", signed=False)
        for bit in range(64):
            if value & (1 << bit):
                vector[bit] += weight
            else:
                vector[bit] -= weight

    result = 0
    for bit, score in enumerate(vector):
        if score >= 0:
            result |= 1 << bit
    return result


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def near_duplicate_metrics(
    texts: Sequence[str],
    maximum_distance: int,
) -> NearDuplicateResult:
    """
    Count records that have an earlier non-exact near duplicate.

    Four 16-bit bands are used for candidate generation. For a Hamming
    threshold of at most three, any qualifying pair must share at least one
    complete band, so this candidate scheme does not miss threshold matches.
    """

    normalized = [normalize_text(text) for text in texts]
    fingerprints = [simhash64(text) for text in normalized]

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    near_duplicate_records = 0
    candidate_pairs_compared = 0

    for index, fingerprint in enumerate(fingerprints):
        candidates: set[int] = set()
        for band in range(4):
            segment = (fingerprint >> (band * 16)) & 0xFFFF
            candidates.update(buckets[(band, segment)])

        is_near_duplicate = False
        for prior_index in candidates:
            if normalized[index] == normalized[prior_index]:
                # Exact duplicates are reported separately.
                continue
            candidate_pairs_compared += 1
            if hamming_distance(fingerprint, fingerprints[prior_index]) <= maximum_distance:
                is_near_duplicate = True
                break

        if is_near_duplicate:
            near_duplicate_records += 1

        for band in range(4):
            segment = (fingerprint >> (band * 16)) & 0xFFFF
            buckets[(band, segment)].append(index)

    return NearDuplicateResult(
        duplicate_records=near_duplicate_records,
        rate=percentage(near_duplicate_records, len(texts)),
        candidate_pairs_compared=candidate_pairs_compared,
    )


def encoding_anomaly_count(text: str) -> int:
    """Count replacement characters, NUL/control characters, and surrogates."""

    anomalies = 0
    for character in text:
        codepoint = ord(character)
        category = unicodedata.category(character)

        if character == "\ufffd":
            anomalies += 1
        elif character == "\x00":
            anomalies += 1
        elif category == "Cs":  # Surrogate code point.
            anomalies += 1
        elif (codepoint < 32 or codepoint == 127) and character not in {"\n", "\r", "\t"}:
            anomalies += 1

    return anomalies


def encoding_metrics(texts: Sequence[str]) -> dict[str, int | float | str]:
    counts = [encoding_anomaly_count(text) for text in texts]
    affected_records = sum(count > 0 for count in counts)
    return {
        "definition": (
            "Unicode replacement characters, NUL bytes, unpaired surrogate "
            "code points, and disallowed ASCII control characters"
        ),
        "affected_records": affected_records,
        "affected_record_rate_percent": percentage(affected_records, len(texts)),
        "total_anomaly_characters": sum(counts),
    }


def infer_context_window(model_name: str, tokenizer: Any, override: int | None) -> int:
    """Return the explicitly configured context window.

    The standalone analyzer does not load model configuration files.
    """
    del model_name, tokenizer
    return 1024 if override is None else override


class WhitespaceTokenizer:
    """Minimal offline tokenizer.

    Tokens are non-whitespace spans. Counts are approximate and are not
    identical to DistilGPT2 BPE token counts.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        del add_special_tokens
        return re.findall(r"\S+", text)


def tokenize_records(
    texts: Sequence[str],
    tokenizer: Any,
) -> tuple[list[int], list[int], list[int], int]:
    character_lengths: list[int] = []
    word_lengths: list[int] = []
    token_lengths: list[int] = []
    total_tokens_with_separators = 0

    for text in texts:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        character_lengths.append(len(text))
        word_lengths.append(len(text.split()))
        token_lengths.append(len(token_ids))
        if token_ids:
            total_tokens_with_separators += len(token_ids) + 1  # EOS separator.

    return character_lengths, word_lengths, token_lengths, total_tokens_with_separators


def token_and_length_metrics(
    texts: Sequence[str],
    tokenizer: Any,
    context_window: int,
    short_threshold: int,
) -> tuple[dict[str, Any], list[int]]:
    character_lengths, word_lengths, token_lengths, total_with_eos = tokenize_records(
        texts, tokenizer
    )

    short_records = sum(length < short_threshold for length in token_lengths)
    exceeding_context = sum(length > context_window for length in token_lengths)
    zero_token_records = sum(length == 0 for length in token_lengths)

    metrics = {
        "characters_per_record": descriptive_statistics(character_lengths),
        "words_per_record": descriptive_statistics(word_lengths),
        "tokens_per_record": descriptive_statistics(token_lengths),
        "zero_token_records": {
            "count": zero_token_records,
            "rate_percent": percentage(zero_token_records, len(texts)),
        },
        "short_records": {
            "threshold_tokens_exclusive": short_threshold,
            "count": short_records,
            "rate_percent": percentage(short_records, len(texts)),
        },
        "context_window_exceedance": {
            "context_window_tokens": context_window,
            "count": exceeding_context,
            "rate_percent": percentage(exceeding_context, len(texts)),
        },
    }
    return metrics, token_lengths


def training_usability_metrics(
    token_lengths: Sequence[int],
    block_size: int,
    max_blocks: int,
) -> dict[str, int | float]:
    nonempty_token_records = sum(length > 0 for length in token_lengths)
    tokens_without_eos = sum(token_lengths)
    total_tokens = tokens_without_eos + nonempty_token_records

    available_complete_blocks = total_tokens // block_size
    blocks_used = (
        available_complete_blocks
        if max_blocks == 0
        else min(available_complete_blocks, max_blocks)
    )
    tokens_used = blocks_used * block_size

    remainder_after_full_blocking = total_tokens % block_size
    complete_block_tokens_excluded_by_cap = max(
        0, (available_complete_blocks - blocks_used) * block_size
    )

    return {
        "block_size": block_size,
        "configured_max_blocks": max_blocks,
        "tokens_without_eos_separators": tokens_without_eos,
        "eos_separators_added": nonempty_token_records,
        "total_tokens_with_eos_separators": total_tokens,
        "available_complete_blocks": available_complete_blocks,
        "blocks_used_by_training_configuration": blocks_used,
        "tokens_used_by_training_configuration": tokens_used,
        "remainder_tokens_after_unlimited_complete_blocking": remainder_after_full_blocking,
        "tokens_not_used_due_to_max_block_cap_or_final_remainder": total_tokens - tokens_used,
        "token_utilization_rate_percent": percentage(tokens_used, total_tokens),
        "complete_block_tokens_excluded_due_to_max_block_cap": complete_block_tokens_excluded_by_cap,
    }


def bounded_metric_score(rate_percent: float, failure_rate_percent: float) -> float:
    """Map a defect rate to 0--100 using a declared failure-rate cap."""

    if failure_rate_percent <= 0:
        raise ValueError("failure_rate_percent must be positive")
    return max(0.0, min(100.0, 100.0 * (1.0 - rate_percent / failure_rate_percent)))


def readiness_score(
    collection: CollectionResult,
    exact_duplicates: dict[str, Any],
    near_duplicates: dict[str, Any],
    encoding: dict[str, Any],
    length_metrics: dict[str, Any],
    usability: dict[str, Any],
) -> dict[str, Any]:
    """Calculate a transparent technical-readiness score from existing metrics.

    The thresholds are declared scoring parameters, not literature-standard
    universal readiness thresholds. The score intentionally excludes semantic,
    governance, fairness, and model-performance evidence.
    """

    empty_rate = percentage(collection.empty_records, collection.raw_records_visited)
    malformed_rate = percentage(collection.malformed_records, collection.raw_records_visited)
    exact_rate = float(exact_duplicates["duplicate_record_rate_percent"])
    near_rate = (
        float(near_duplicates["near_duplicate_record_rate_percent"])
        if near_duplicates.get("status") == "assessed"
        else None
    )
    encoding_rate = float(encoding["affected_record_rate_percent"])
    zero_rate = float(length_metrics["zero_token_records"]["rate_percent"])
    short_rate = float(length_metrics["short_records"]["rate_percent"])
    context_rate = float(length_metrics["context_window_exceedance"]["rate_percent"])

    max_blocks = int(usability["configured_max_blocks"])
    available_blocks = int(usability["available_complete_blocks"])
    if max_blocks > 0:
        block_sufficiency = min(100.0, percentage(available_blocks, max_blocks))
    else:
        total_tokens = int(usability["total_tokens_with_eos_separators"])
        complete_tokens = available_blocks * int(usability["block_size"])
        block_sufficiency = min(100.0, percentage(complete_tokens, total_tokens))

    definitions: list[dict[str, Any]] = [
        {"metric": "empty_record_rate", "weight": 5.0, "failure_rate_percent": 80.0, "observed_rate_percent": empty_rate},
        {"metric": "malformed_record_rate", "weight": 15.0, "failure_rate_percent": 5.0, "observed_rate_percent": malformed_rate},
        {"metric": "exact_duplicate_rate", "weight": 15.0, "failure_rate_percent": 20.0, "observed_rate_percent": exact_rate},
        {"metric": "encoding_anomaly_rate", "weight": 15.0, "failure_rate_percent": 2.0, "observed_rate_percent": encoding_rate},
        {"metric": "zero_token_record_rate", "weight": 10.0, "failure_rate_percent": 1.0, "observed_rate_percent": zero_rate},
        {"metric": "short_record_rate", "weight": 10.0, "failure_rate_percent": 20.0, "observed_rate_percent": short_rate},
        {"metric": "context_exceedance_rate", "weight": 10.0, "failure_rate_percent": 20.0, "observed_rate_percent": context_rate},
    ]
    if near_rate is not None:
        definitions.append({"metric": "near_duplicate_rate", "weight": 10.0, "failure_rate_percent": 15.0, "observed_rate_percent": near_rate})
    definitions.append({
        "metric": "training_block_sufficiency",
        "weight": 10.0,
        "direct_score_percent": block_sufficiency,
    })

    weighted_total = 0.0
    total_weight = 0.0
    components: dict[str, Any] = {}
    for item in definitions:
        weight = float(item["weight"])
        if "direct_score_percent" in item:
            component_score = float(item["direct_score_percent"])
        else:
            component_score = bounded_metric_score(
                float(item["observed_rate_percent"]),
                float(item["failure_rate_percent"]),
            )
        weighted_total += component_score * weight
        total_weight += weight
        components[item["metric"]] = {**item, "score_percent": round(component_score, 4)}

    overall = weighted_total / total_weight if total_weight else 0.0
    if overall >= 90:
        band = "high"
    elif overall >= 75:
        band = "moderate"
    elif overall >= 50:
        band = "low"
    else:
        band = "very_low"

    return {
        "overall_score_percent": round(overall, 4),
        "readiness_band": band,
        "score_type": "technical_readiness_only",
        "aggregation": "weighted arithmetic mean with renormalization when near-duplicate analysis is disabled",
        "components": components,
    }


def sample_sha256(texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
    return digest.hexdigest()


def save_sample(path: Path, texts: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")






def analyze_text_dataset(
    train_file: str | Path,
    output_path: str | Path,
    *,
    dataset_name: str | None = None,
    text_field: str = "text",
    max_texts: int = 3000,
    block_size: int = 128,
    max_blocks: int = 2000,
    short_token_threshold: int = 5,
    context_window: int = 1024,
    seed: int = 42,
    simhash_distance: int = 3,
    disable_near_duplicates: bool = False,
    save_sample_path: str | Path | None = None,
) -> dict[str, Any]:
    """Analyze a local text dataset, save JSON, and return the report."""

    input_path = Path(train_file)
    result_path = Path(output_path)
    sample_path = Path(save_sample_path) if save_sample_path else None

    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(input_path)
    if input_path.suffix.lower() not in {".txt", ".json", ".jsonl"}:
        raise ValueError("train_file must be .txt, .json, or .jsonl")
    if not text_field.strip():
        raise ValueError("text_field must not be empty")
    if max_texts < 0:
        raise ValueError("max_texts must be 0 or greater")
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    if max_blocks < 0:
        raise ValueError("max_blocks must be 0 or greater")
    if short_token_threshold < 0:
        raise ValueError("short_token_threshold must be 0 or greater")
    if context_window < 1:
        raise ValueError("context_window must be at least 1")
    if not 0 <= simhash_distance <= 3:
        raise ValueError("simhash_distance must be between 0 and 3")

    collection = collect_training_sample(
        iter_local_records(input_path, text_field),
        max_texts,
    )
    texts = collection.texts
    tokenizer = WhitespaceTokenizer()

    length_metrics, token_lengths = token_and_length_metrics(
        texts=texts,
        tokenizer=tokenizer,
        context_window=context_window,
        short_threshold=short_token_threshold,
    )

    exact_duplicates = exact_duplicate_metrics(texts)
    if disable_near_duplicates:
        near_duplicates: dict[str, Any] = {
            "status": "not_assessed",
            "reason": "Disabled by disable_near_duplicates",
        }
    else:
        result = near_duplicate_metrics(texts, simhash_distance)
        near_duplicates = {
            "status": "assessed",
            "method": "64-bit SimHash over normalized word trigrams",
            "maximum_hamming_distance": simhash_distance,
            "exact_duplicates_excluded": True,
            "near_duplicate_records": result.duplicate_records,
            "near_duplicate_record_rate_percent": result.rate,
            "candidate_pairs_compared": result.candidate_pairs_compared,
        }

    if sample_path is not None:
        save_sample(sample_path, texts)

    encoding = encoding_metrics(texts)
    usability = training_usability_metrics(
        token_lengths=token_lengths,
        block_size=block_size,
        max_blocks=max_blocks,
    )
    score = readiness_score(
        collection=collection,
        exact_duplicates=exact_duplicates,
        near_duplicates=near_duplicates,
        encoding=encoding,
        length_metrics=length_metrics,
        usability=usability,
    )

    report = {
        "schema_version": "1.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "dataset_key": dataset_name or input_path.stem,
            "source": "local_file",
            "local_file": str(input_path.resolve()),
            "file_format": input_path.suffix.lower().lstrip("."),
            "text_field": text_field,
            "network_access": "disabled",
        },
        "analysis_scope": {
            "sampling_method": "first non-empty records in source order",
            "requested_nonempty_records": max_texts,
            "analyzed_nonempty_records": len(texts),
            "raw_records_visited": collection.raw_records_visited,
            "complete_split_scanned": collection.complete_split_scanned,
            "scope_label": (
                "complete_split"
                if collection.complete_split_scanned
                else "training_sample"
            ),
            "sample_sha256": sample_sha256(texts),
            "seed": seed,
            "saved_sample": str(sample_path) if sample_path else None,
        },
        "model_tokenizer_context": {
            "tokenizer_class": tokenizer.__class__.__name__,
            "tokenization_mode": "offline_whitespace",
            "tokenization_note": (
                "Token counts are approximate and are not DistilGPT2 BPE counts."
            ),
            "context_window_tokens": context_window,
        },
        "quality_and_integrity": {
            "empty_records": {
                "count": collection.empty_records,
                "rate_over_raw_records_visited_percent": percentage(
                    collection.empty_records,
                    collection.raw_records_visited,
                ),
            },
            "malformed_records": {
                "count": collection.malformed_records,
                "rate_over_raw_records_visited_percent": percentage(
                    collection.malformed_records,
                    collection.raw_records_visited,
                ),
            },
            "exact_duplicates": exact_duplicates,
            "near_duplicates": near_duplicates,
            "encoding_anomalies": encoding,
        },
        "length_and_tokenization": length_metrics,
        "training_usability": usability,
        "readiness_score": score,
        "configuration": {
            "train_file": str(input_path),
            "output_path": str(result_path),
            "dataset_name": dataset_name,
            "text_field": text_field,
            "max_texts": max_texts,
            "block_size": block_size,
            "max_blocks": max_blocks,
            "short_token_threshold": short_token_threshold,
            "context_window": context_window,
            "seed": seed,
            "simhash_distance": simhash_distance,
            "disable_near_duplicates": disable_near_duplicates,
            "save_sample_path": str(sample_path) if sample_path else None,
        },
        "runtime": {
            "network_access": "disabled",
            "external_dependencies": [],
            "python_standard_library_only": True,
        },
    }

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return report
