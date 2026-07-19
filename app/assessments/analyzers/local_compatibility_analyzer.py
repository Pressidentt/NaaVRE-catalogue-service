#!/usr/bin/env python3
"""
Local dataset model compatibility analyzer for API/service integration.

This module is intentionally NOT a command-line program. Import one of the
public functions below from an API route, service class, background worker, or
test suite.

INPUT SCHEMA
------------
`analyze_compatibility()` accepts Python mappings that contain either:

1. Wrapped normalized cards::

    model_card = {"model_metadata": { ... }}
    dataset_card = {"dataset_metadata": { ... }}

2. Unwrapped normalized card bodies::

    model_card = {
        "model_id": "...",
        "modality": ["image"],
        "task": {"primary": "image-classification"},
        "input_schema": {"fields": [...]},
        ...
    }

    dataset_card = {
        "dataset_id": "...",
        "modality": ["image"],
        "task_categories": ["image-classification"],
        "schema": {"fields": [...]},
        ...
    }

`config` must be the parsed compatibility_config.yaml mapping. For local use,
`analyze_compatibility_files()` can load model, dataset, and configuration
YAML/JSON files before invoking the same in-memory analyzer.

OUTPUT SCHEMA
-------------
A single dataset returns::

    {
        "compatibility_result": {
            "assessment_version": "0.1",
            "model_id": "...",
            "dataset_id": "...",
            "status": {"value": "...", "reason": "..."},
            "scores": {
                "technical": {"value": 0.0, "dimensions": {...}},
                "semantic": {"value": 0.0, "dimensions": {...}},
                "raw_overall": {"value": 0.0, "formula": "..."},
                "critical_cap": {...},
                "final_overall": {"value": 0.0, "scale": 100}
            },
            "transformations": {...},
            "eligibility": {...},
            "metadata_quality": {...},
            "evidence": {...},
            "explanation": {...}
        }
    }

Several datasets return::

    {"assessments": [<single-result>, <single-result>, ...]}

DEFAULT API CALL (HYBRID MODE)
------------------------------
Hybrid mode first applies deterministic aliases and ontology rules. It loads a
local sentence-transformer only when free-text semantics remain unresolved::

    from compatibility_analyzer import analyze_compatibility_files

    result = analyze_compatibility_files(
        model_path="cards/model.yaml",
        dataset_paths=["cards/dataset_a.yaml", "cards/dataset_b.yaml"],
        config_path="compatibility_config.yaml",
        semantic_mode="hybrid",  # default
    )

No files are written by default. The caller owns serialization, persistence,
HTTP response formatting, logging, and error handling.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


def load_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    value = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


def save_file(value: Any, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")


def unwrap(card: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = card.get(key, card)
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected {key} object")
    return dict(value)


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def nested(data: Mapping[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def first(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def token(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-").replace("/", "-")
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9+\-]+", "-", text)).strip("-")


def label_token(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s_/]+", "-", text)
    return re.sub(r"[^a-z0-9+\-]+", "", text).strip("-")


def clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def weighted(scores: Mapping[str, float | None], weights: Mapping[str, float]) -> float:
    pairs = [(float(scores[k]), float(w)) for k, w in weights.items() if scores.get(k) is not None]
    denominator = sum(w for _, w in pairs)
    return sum(score * w for score, w in pairs) / denominator if denominator else 0.0


def record(score: float | None, method: str, confidence: float | None, explanations: Sequence[str], **extra: Any) -> dict[str, Any]:
    output: dict[str, Any] = {
        "score": None if score is None else round(float(score), 4),
        "method": method,
        "confidence": None if confidence is None else round(float(confidence), 4),
        "explanation": list(explanations),
    }
    output.update(extra)
    return output


def tristate(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = token(value)
    if text in {"true", "yes", "allowed", "1"}:
        return True
    if text in {"false", "no", "prohibited", "0"}:
        return False
    return None


class SemanticEngine:
    """Controlled ontology first; local embeddings only for unresolved free text."""

    def __init__(self, config: Mapping[str, Any], mode: str, model_name: str) -> None:
        self.config = config
        self.mode = mode
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install sentence-transformers, or set semantic_mode to 'lexical' or 'off'") from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def similarity(self, left: str, right: str) -> float:
        if self.mode in {"hybrid", "embeddings"}:
            embeddings = self._load().encode([left, right], normalize_embeddings=True, convert_to_tensor=True)
            cosine = float((embeddings[0] @ embeddings[1]).item())
            return clamp((cosine + 1.0) / 2.0)
        left_terms = set(re.findall(r"[a-z0-9]+", left.lower())) - {"image", "images", "data", "dataset", "classification"}
        right_terms = set(re.findall(r"[a-z0-9]+", right.lower())) - {"image", "images", "data", "dataset", "classification"}
        return len(left_terms & right_terms) / len(left_terms | right_terms) if left_terms and right_terms else 0.0

    def relation(self, similarity: float) -> tuple[str, float]:
        thresholds = self.config["semantic"]["embedding_relation_thresholds"]
        scores = self.config["semantic"]["relation_scores"]
        for name, key in [("exact", "exact"), ("closely-related", "closely_related"), ("related", "related"), ("distant", "distant")]:
            if similarity >= float(thresholds[key]):
                return name, float(scores[name])
        return "unrelated", float(scores["unrelated"])


class AssessmentEngine:
    def __init__(self, config: Mapping[str, Any], semantic_mode: str, embedding_model: str, embed_labels: bool = False) -> None:
        self.cfg = config
        self.semantic = SemanticEngine(config, semantic_mode, embedding_model)
        self.semantic_mode = semantic_mode
        self.embed_labels = embed_labels

    # ---------- normalized card access ----------
    def modalities(self, card: Mapping[str, Any]) -> list[str]:
        return [token(x) for x in as_list(first(card.get("modality"), card.get("modalities"), []))]

    def normalize_task(self, value: Any) -> str:
        if isinstance(value, Mapping):
            value = first(value.get("primary"), value.get("name"), value.get("task"))
        raw = token(value)
        aliases = {
            "classification": "classification",
            "image-classification": "image-classification",
            "text-classification": "text-classification",
            "causal-language-modeling": "causal-language-modeling",
            "text-generation": "text-generation",
            "object-detection": "object-detection",
            "segmentation": "segmentation",
            "regression": "regression",
            "retrieval": "retrieval",
            "clustering": "clustering",
        }
        aliases.update(self.cfg.get("task_aliases", {}))
        return aliases.get(raw, raw)

    def model_task(self, model: Mapping[str, Any]) -> str:
        return self.normalize_task(model.get("task"))

    def dataset_tasks(self, dataset: Mapping[str, Any]) -> list[str]:
        return [self.normalize_task(x) for x in as_list(first(dataset.get("task_categories"), dataset.get("tasks"), dataset.get("task"), []))]

    @staticmethod
    def fields(card: Mapping[str, Any], model: bool = False) -> list[dict[str, Any]]:
        schema = card.get("input_schema" if model else "schema", {})
        if not isinstance(schema, Mapping):
            return []
        return [dict(x) for x in schema.get("fields", []) if isinstance(x, Mapping)]

    @staticmethod
    def labels(card: Mapping[str, Any], model: bool = False) -> list[str]:
        path = "output_schema.labels" if model else "label_schema.labels"
        return [str(x) for x in as_list(nested(card, path, []))]

    @staticmethod
    def domains(card: Mapping[str, Any], model: bool = False) -> list[str]:
        value = card.get("domain", [])
        if model and isinstance(value, Mapping):
            value = first(value.get("target"), value.get("values"), [])
        return [token(x) for x in as_list(value)]

    @staticmethod
    def languages(card: Mapping[str, Any]) -> list[str]:
        return [token(x) for x in as_list(card.get("language", []))]

    @staticmethod
    def find_type(fields: Sequence[Mapping[str, Any]], wanted: str) -> Mapping[str, Any] | None:
        aliases = {
            "text": {"text", "string"}, "string": {"text", "string"},
            "image": {"image"}, "categorical": {"categorical", "class-label", "label"},
            "number": {"number", "numeric", "float", "integer"},
        }
        accepted = aliases.get(token(wanted), {token(wanted)})
        return next((field for field in fields if token(field.get("type")) in accepted), None)

    # ---------- technical ----------
    def modality(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        model_values, dataset_values = set(self.modalities(model)), set(self.modalities(dataset))
        shared = sorted(model_values & dataset_values)
        if shared:
            return record(1.0, "exact", 1.0, [f"Shared modality: {', '.join(shared)}."], relation="exact")
        conversions = []
        best = 0.0
        for source in dataset_values:
            for target in model_values:
                rule = self.cfg.get("modality_conversions", {}).get(source, {}).get(target)
                if rule:
                    best = max(best, float(rule["score"]))
                    conversions.append(rule["transformation"])
        if conversions:
            return record(best, "rule-based", 1.0, [f"Available modality conversion: {x}." for x in conversions], relation="convertible")
        return record(0.0, "exact", 1.0, ["Dataset modality cannot satisfy the model modality."], relation="incompatible")

    def transformation(self, transformation_id: str, source: str, target: str) -> dict[str, Any]:
        definition = self.cfg["transformations"].get(transformation_id, {"supported": False, "penalty": 1.0})
        return {
            "transformation_id": transformation_id,
            "source_representation": source,
            "target_representation": target,
            "supported": bool(definition.get("supported", False)),
            "penalty": float(definition.get("penalty", 1.0)),
            "explanation": definition.get("description", "Transformation is not described."),
        }

    @staticmethod
    def dedupe(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out, seen = [], set()
        for item in items:
            key = (item.get("transformation_id"), item.get("source_representation"), item.get("target_representation"))
            if key not in seen:
                seen.add(key)
                out.append(dict(item))
        return out

    def input_schema(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
        required = [x for x in self.fields(model, True) if x.get("required", True)]
        available = self.fields(dataset, False)
        transforms: list[dict[str, Any]] = []
        scores, explanations = [], []
        missing = False
        if not required:
            return record(0.5, "missing-metadata", 0.35, ["Model input schema is missing."]), transforms, False
        for need in required:
            kind = token(need.get("type"))
            found = self.find_type(available, kind)
            if not found:
                missing = True
                scores.append(0.0)
                explanations.append(f"Required field type '{kind}' is missing.")
                continue
            parts = [1.0]
            explanations.append(f"Dataset field '{found.get('name', '?')}' supplies required type '{kind}'.")
            if kind == "image":
                m_channels = first(need.get("channels"), nested(model, "preprocessing.channel_conversion.required_channels"))
                d_channels = found.get("channels")
                if m_channels is not None and d_channels is not None:
                    if int(m_channels) == int(d_channels):
                        parts.append(1.0)
                        explanations.append("Image channel count matches.")
                    elif int(d_channels) == 1 and int(m_channels) == 3:
                        parts.append(0.85)
                        transforms.append(self.transformation("grayscale_to_rgb", "1-channel grayscale", "3-channel RGB"))
                        explanations.append("Grayscale can be converted to RGB.")
                    else:
                        parts.append(0.0)
                        explanations.append("Channel conversion is unsupported.")
                mh = first(need.get("height"), nested(model, "preprocessing.resize.target_height"))
                mw = first(need.get("width"), nested(model, "preprocessing.resize.target_width"))
                dh, dw = found.get("height"), found.get("width")
                if None not in (mh, mw, dh, dw):
                    if (int(mh), int(mw)) == (int(dh), int(dw)):
                        parts.append(1.0)
                        explanations.append("Image dimensions match.")
                    else:
                        parts.append(0.9)
                        transforms.append(self.transformation("image_resize", f"{dw}x{dh}", f"{mw}x{mh}"))
                        explanations.append(f"Resize {dw}x{dh} to {mw}x{mh}.")
                mc, dc = token(need.get("color_space")), token(found.get("color_space"))
                if mc and dc:
                    parts.append(1.0 if mc == dc else 0.85 if dc == "grayscale" and mc == "rgb" else 0.4)
            scores.append(sum(parts) / len(parts))
        return record(sum(scores) / len(scores) if scores else 0.0, "rule-based", 1.0 if available else 0.4, explanations, missing_required=missing), self.dedupe(transforms), missing

    def add_model_preprocessing(self, model: Mapping[str, Any], transforms: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if nested(model, "preprocessing.tensor_conversion.required", False):
            transforms.append(self.transformation("image_to_tensor", "decoded image", "model tensor"))
        if nested(model, "preprocessing.normalization.required", False):
            transforms.append(self.transformation("normalize", "raw tensor", "normalized tensor"))
        tokenizer = nested(model, "preprocessing.tokenizer")
        if tokenizer:
            transforms.append(self.transformation("tokenize_text", "raw text", f"tokens using {tokenizer}"))
        return self.dedupe(transforms)

    def preprocessing(self, transforms: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], bool]:
        unsupported = [x for x in transforms if not x.get("supported")]
        penalty = sum(float(x.get("penalty", 0.0)) for x in transforms)
        executable = not unsupported
        score = 0.0 if unsupported else clamp(1.0 - penalty)
        explanation = ([f"Unsupported transformation: {x['transformation_id']}." for x in unsupported] if unsupported else
                       [f"Supported transformation '{x['transformation_id']}' has penalty {x['penalty']:.2f}." for x in transforms] or
                       ["No preprocessing transformation is required."])
        return record(score, "rule-based", 1.0, explanation, executable=executable, total_penalty=round(penalty, 4)), executable

    def training_requirements(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        task = self.model_task(model)
        rule = self.cfg.get("training_requirements", {}).get(task)
        if not rule:
            return record(0.6, "unknown-task", 0.4, [f"No training rule configured for '{task}'."])
        fields = self.fields(dataset)
        missing = [kind for kind in rule.get("required_field_types", []) if self.find_type(fields, kind) is None]
        if rule.get("requires_labels") and not self.labels(dataset) and self.find_type(fields, "categorical") is None:
            missing.append("labels")
        return (record(0.0, "rule-based", 1.0, [f"Missing training requirement: {x}." for x in missing], missing=missing)
                if missing else record(1.0, "rule-based", 1.0, [f"Dataset satisfies requirements for '{task}'."], missing=[]))

    # ---------- semantic ----------
    def task(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        target, candidates = self.model_task(model), self.dataset_tasks(dataset)
        if target in candidates:
            return record(1.0, "exact", 1.0, [f"Dataset supports target task '{target}'."], relation="exact")
        families = self.cfg.get("task_families", {})
        if families.get(target) and families.get(target) in {families.get(x) for x in candidates}:
            return record(float(self.cfg["semantic"]["task_relation_scores"]["same-family"]), "taxonomy", 0.95, ["Model and dataset tasks belong to the same family."], relation="same-family")
        if not candidates:
            return record(float(self.cfg["semantic"]["task_relation_scores"]["unknown"]), "missing-metadata", 0.25, ["Dataset task metadata is missing."], relation="unknown")
        return record(0.0, "taxonomy", 0.9, [f"Dataset tasks {candidates} do not match '{target}'."], relation="unrelated")

    def canonical_label(self, value: str) -> str:
        normalized = label_token(value)
        return label_token(self.cfg.get("label_aliases", {}).get(normalized, normalized))

    def label_schema(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        targets, sources = self.labels(model, True), self.labels(dataset, False)
        if not targets and not sources:
            return record(None, "not-applicable", None, ["No closed label space is declared."], applicable=False)
        if not targets or not sources:
            return record(0.0, "missing-metadata", 0.4, ["One card does not declare labels."], applicable=True, relation="unknown", semantic_overlap=0.0, cardinality_match=0.0, mapping_quality=0.0)
        target_norm, source_norm = [self.canonical_label(x) for x in targets], [self.canonical_label(x) for x in sources]
        used_t, used_s, mappings = set(), set(), []
        for si, source in enumerate(source_norm):
            for ti, target in enumerate(target_norm):
                if ti not in used_t and source == target:
                    used_s.add(si); used_t.add(ti)
                    mappings.append({"dataset_label": sources[si], "model_label": targets[ti], "method": "exact-or-alias", "similarity": 1.0})
                    break
        if self.embed_labels and self.semantic_mode in {"hybrid", "embeddings"}:
            threshold = float(self.cfg["semantic"]["label_embedding_match_threshold"])
            candidates = []
            for si in range(len(sources)):
                if si in used_s: continue
                for ti in range(len(targets)):
                    if ti in used_t: continue
                    similarity = self.semantic.similarity(sources[si], targets[ti])
                    if similarity >= threshold:
                        candidates.append((similarity, si, ti))
            for similarity, si, ti in sorted(candidates, reverse=True):
                if si in used_s or ti in used_t: continue
                used_s.add(si); used_t.add(ti)
                mappings.append({"dataset_label": sources[si], "model_label": targets[ti], "method": "embedding", "similarity": round(similarity, 4)})
        denominator = max(len(targets), len(sources), 1)
        overlap = len(mappings) / denominator
        cardinality = min(len(targets), len(sources)) / max(len(targets), len(sources))
        mapping_quality = sum(float(x["similarity"]) for x in mappings) / denominator if mappings else 0.0
        weights = self.cfg["semantic"]["label_formula_weights"]
        score = float(weights["semantic_overlap"]) * overlap + float(weights["cardinality_match"]) * cardinality + float(weights["mapping_quality"]) * mapping_quality
        relation = "exact" if overlap == 1 and cardinality == 1 else "partial-overlap" if overlap else "no-semantic-overlap"
        explanation = [f"Matched {len(mappings)} of {denominator} label concepts.", f"Class cardinality ratio: {cardinality:.2f}."]
        if not overlap:
            explanation.append("Matching numeric class count does not imply matching class meaning.")
        return record(score, "exact+ontology" + ("+embedding" if self.embed_labels else ""), 0.98, explanation, applicable=True, relation=relation, semantic_overlap=round(overlap, 4), cardinality_match=round(cardinality, 4), mapping_quality=round(mapping_quality, 4), mappings=mappings, model_labels=targets, dataset_labels=sources)

    def canonical_domains(self, values: Sequence[str]) -> set[str]:
        aliases = self.cfg.get("domain_aliases", {})
        return {token(aliases.get(token(x), token(x))) for x in values}

    def domain(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        model_values, dataset_values = self.domains(model, True), self.domains(dataset)
        if not model_values or not dataset_values:
            return record(float(self.cfg["semantic"]["relation_scores"]["unknown"]), "missing-metadata", 0.25, ["Domain metadata is missing."], relation="unknown", shared_concepts=[], semantic_conflicts=[])
        mg, dg = self.canonical_domains(model_values), self.canonical_domains(dataset_values)
        scores = self.cfg["semantic"]["relation_scores"]
        candidates = []
        for left in mg:
            for right in dg:
                if left == right:
                    candidates.append((float(scores["exact"]), "exact", left, right))
                else:
                    relation = nested(self.cfg.get("domain_relations", {}), f"{left}.{right}")
                    if relation:
                        candidates.append((float(scores[relation]), relation, left, right))
        raw_similarity = None
        if candidates:
            score, relation, left, right = max(candidates)
            method, confidence = "controlled-vocabulary", 0.97
            conflicts = [] if relation not in {"unrelated", "conflicting"} else [f"Domain group '{left}' differs from '{right}'."]
        elif self.semantic_mode == "off":
            relation, score, method, confidence, conflicts = "unknown", float(scores["unknown"]), "unavailable", 0.2, []
        else:
            raw_similarity = self.semantic.similarity(", ".join(model_values), ", ".join(dataset_values))
            relation, score = self.semantic.relation(raw_similarity)
            method, confidence, conflicts = ("embedding" if self.semantic_mode in {"hybrid", "embeddings"} else "lexical"), 0.75, []
        explanation = [f"Model domain: {', '.join(model_values)}.", f"Dataset domain: {', '.join(dataset_values)}.", f"Relation: {relation}."]
        if raw_similarity is not None:
            explanation.append(f"Raw semantic similarity: {raw_similarity:.4f}.")
        return record(score, method, confidence, explanation, relation=relation, raw_similarity=None if raw_similarity is None else round(raw_similarity, 4), shared_concepts=sorted(mg & dg), semantic_conflicts=conflicts, model_domain_groups=sorted(mg), dataset_domain_groups=sorted(dg))

    def language(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        if "text" not in set(self.modalities(model)) and "multimodal" not in set(self.modalities(model)):
            return record(None, "not-applicable", None, ["Language is not applicable."], applicable=False)
        ml, dl = set(self.languages(model)), set(self.languages(dataset))
        if not ml or not dl:
            return record(float(self.cfg["semantic"]["language_scores"]["unknown"]), "missing-metadata", 0.3, ["Language metadata is missing."], applicable=True, relation="unknown")
        if ml & dl:
            return record(1.0, "exact", 1.0, [f"Shared language: {sorted(ml & dl)}."], applicable=True, relation="exact")
        if "multilingual" in ml:
            return record(float(self.cfg["semantic"]["language_scores"]["multilingual"]), "rule-based", 0.85, ["Model is declared multilingual."], applicable=True, relation="supported")
        return record(0.0, "exact", 0.95, [f"Model languages {sorted(ml)} do not include {sorted(dl)}."], applicable=True, relation="unsupported")

    # ---------- confidence, eligibility, result ----------
    def eligibility(self, dataset: Mapping[str, Any]) -> dict[str, Any]:
        allowed = dataset.get("allowed_uses", {}) if isinstance(dataset.get("allowed_uses", {}), Mapping) else {}
        training = tristate(first(allowed.get("training"), allowed.get("commercial_training")))
        commercial, redistribution = tristate(allowed.get("commercial_training")), tristate(allowed.get("redistribution"))
        reasons = []
        if training is False: reasons.append("Dataset metadata explicitly prohibits training.")
        if training is None: reasons.append("Training permission is unknown.")
        if commercial is None: reasons.append("Commercial training permission is unknown.")
        if redistribution is None: reasons.append("Redistribution permission is unknown.")
        return {"training_allowed": "unknown" if training is None else training, "commercial_training_allowed": "unknown" if commercial is None else commercial, "redistribution_allowed": "unknown" if redistribution is None else redistribution, "blocked": training is False, "reasons": reasons}

    @staticmethod
    def coverage(card: Mapping[str, Any], paths: Sequence[str]) -> float:
        return sum(nested(card, p) not in (None, "", [], {}) for p in paths) / len(paths) if paths else 1.0

    def source_reliability(self, cards: Sequence[Mapping[str, Any]]) -> float:
        table = self.cfg["confidence"]["source_reliability"]
        values = []
        for card in cards:
            provenance = card.get("metadata_provenance", {})
            types = as_list(provenance.get("source_type", [])) if isinstance(provenance, Mapping) else []
            values.append(max([float(table.get(token(x), table["unknown"])) for x in types], default=float(table["unknown"])))
        return sum(values) / len(values)

    def status(self, score: float, blocked: bool, rule: str | None) -> str:
        if blocked: return "blocked"
        if rule in {"incompatible-modality", "missing-required-input", "unavailable-preprocessing"}: return "technically-incompatible"
        if rule in {"zero-label-semantic-overlap", "unsupported-training-requirements"}: return "target-task-incompatible"
        thresholds = self.cfg["status_thresholds"]
        if score >= thresholds["highly_compatible"]: return "highly-compatible"
        if score >= thresholds["compatible_with_adaptation"]: return "compatible-with-adaptation"
        if score >= thresholds["partially_compatible"]: return "partially-compatible"
        if score >= thresholds["weakly_compatible"]: return "weakly-compatible"
        return "target-task-incompatible"

    def assess(self, model: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
        modality = self.modality(model, dataset)
        input_schema, transforms, missing_input = self.input_schema(model, dataset)
        transforms = self.add_model_preprocessing(model, transforms)
        preprocessing, executable = self.preprocessing(transforms)
        training = self.training_requirements(model, dataset)
        task = self.task(model, dataset)
        labels = self.label_schema(model, dataset)
        domain = self.domain(model, dataset)
        language = self.language(model, dataset)

        technical = weighted({"modality": modality["score"], "input_schema": input_schema["score"], "preprocessing": preprocessing["score"], "training_requirements": training["score"]}, self.cfg["weights"]["technical"])
        semantic = weighted({"task": task["score"], "labels": labels["score"] if labels.get("applicable", True) else None, "domain": domain["score"], "language": language["score"] if language.get("applicable", True) else None}, self.cfg["weights"]["semantic"])
        raw = 100 * math.sqrt(max(technical, 0) * max(semantic, 0))

        cap_cfg, caps = self.cfg["critical_caps"], []
        if modality["score"] == 0: caps.append({"rule_id": "incompatible-modality", "maximum_score": cap_cfg["incompatible_modality"], "reason": "Required modality is unavailable and not convertible."})
        if missing_input: caps.append({"rule_id": "missing-required-input", "maximum_score": cap_cfg["missing_required_input"], "reason": "A required input field is missing."})
        if not executable: caps.append({"rule_id": "unavailable-preprocessing", "maximum_score": cap_cfg["unavailable_preprocessing"], "reason": "A required transformation is unavailable."})
        if training["score"] == 0: caps.append({"rule_id": "unsupported-training-requirements", "maximum_score": cap_cfg["unsupported_training_requirements"], "reason": "Dataset does not satisfy the training objective."})
        if labels.get("applicable") and labels.get("relation") == "no-semantic-overlap": caps.append({"rule_id": "zero-label-semantic-overlap", "maximum_score": cap_cfg["zero_label_semantic_overlap"], "reason": "Closed-set labels do not match the model output meanings."})
        if caps:
            active = min(caps, key=lambda x: float(x["maximum_score"]))
            final = min(raw, float(active["maximum_score"]))
            critical = {"applied": True, **active, "all_triggered_rules": caps}
        else:
            final, critical = raw, {"applied": False, "maximum_score": None, "rule_id": None, "reason": None, "all_triggered_rules": []}

        eligibility = self.eligibility(dataset)
        model_cov = self.coverage(model, self.cfg["confidence"]["required_model_paths"])
        dataset_cov = self.coverage(dataset, self.cfg["confidence"]["required_dataset_paths"])
        source_rel = self.source_reliability([model, dataset])
        semantic_confidences = [x["confidence"] for x in [task, labels, domain, language] if x.get("confidence") is not None]
        semantic_conf = sum(semantic_confidences) / len(semantic_confidences) if semantic_confidences else 0.3
        cw = self.cfg["confidence"]["weights"]
        confidence = cw["metadata_coverage"] * ((model_cov + dataset_cov) / 2) + cw["source_reliability"] * source_rel + cw["semantic_analysis"] * semantic_conf
        status = self.status(final, eligibility["blocked"], critical.get("rule_id"))

        positives, negatives = [], []
        for name, dimension in [("modality", modality), ("input schema", input_schema), ("preprocessing", preprocessing), ("training requirements", training), ("task", task), ("labels", labels), ("domain", domain), ("language", language)]:
            score = dimension.get("score")
            if score is None: continue
            (positives if score >= 0.75 else negatives if score <= 0.35 else []).append(f"{name}: {score:.2f}")

        model_name = str(first(model.get("model_id"), model.get("id"), "unknown-model"))
        dataset_name = str(first(dataset.get("dataset_id"), dataset.get("id"), "unknown-dataset"))
        summary = f"Dataset '{dataset_name}' received {final:.1f}/100 compatibility with model '{model_name}'."
        if critical["applied"]: summary += f" Score capped by '{critical['rule_id']}'."

        return {"compatibility_result": {
            "assessment_version": str(self.cfg.get("assessment_version", "0.1")),
            "model_id": model_name,
            "dataset_id": dataset_name,
            "target_context": {"task": self.model_task(model), "intended_use": str(first(nested(model, "intended_use.description"), model.get("intended_use"), "")), "evaluation_domain": self.domains(model, True)},
            "status": {"value": status, "reason": critical.get("reason") or "Derived from final score."},
            "scores": {
                "technical": {"value": round(technical, 4), "dimensions": {"modality_match": modality, "input_schema_match": input_schema, "preprocessing_match": preprocessing, "training_requirements_match": training}},
                "semantic": {"value": round(semantic, 4), "dimensions": {"task_match": task, "label_schema_match": labels, "domain_match": domain, "language_match": language}},
                "raw_overall": {"value": round(raw, 2), "formula": "100 * sqrt(technical_score * semantic_score)"},
                "critical_cap": critical,
                "final_overall": {"value": round(final, 2), "scale": 100},
            },
            "transformations": {"executable": executable, "total_penalty": preprocessing.get("total_penalty", 0), "steps": transforms},
            "eligibility": eligibility,
            "metadata_quality": {"model_metadata_coverage": round(model_cov, 4), "dataset_metadata_coverage": round(dataset_cov, 4), "source_reliability": round(source_rel, 4), "semantic_analysis_confidence": round(semantic_conf, 4), "overall_confidence": round(confidence, 4)},
            "evidence": {"compatible_transformations": [x["transformation_id"] for x in transforms if x.get("supported")], "missing_metadata": [f"model.{p}" for p in self.cfg["confidence"]["required_model_paths"] if nested(model, p) in (None, "", [], {})] + [f"dataset.{p}" for p in self.cfg["confidence"]["required_dataset_paths"] if nested(dataset, p) in (None, "", [], {})]},
            "explanation": {"summary": summary, "positive_factors": positives, "negative_factors": negatives, "recommendation": "Do not use for the declared target task." if "incompatible" in status else "Review transformations and validate on a held-out target set." if final < 85 else "Suitable after applying declared preprocessing."},
        }}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

SUPPORTED_SEMANTIC_MODES = {"hybrid", "embeddings", "lexical", "off"}
DEFAULT_SEMANTIC_MODE = "hybrid"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _validate_semantic_mode(semantic_mode: str) -> None:
    if semantic_mode not in SUPPORTED_SEMANTIC_MODES:
        allowed = ", ".join(sorted(SUPPORTED_SEMANTIC_MODES))
        raise ValueError(
            f"Unsupported semantic_mode {semantic_mode!r}. Expected one of: {allowed}."
        )


def analyze_compatibility(
    model_card: Mapping[str, Any],
    dataset_cards: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    semantic_mode: str = DEFAULT_SEMANTIC_MODE,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embed_labels: bool = False,
) -> dict[str, Any]:
    """Analyze one model against one or more normalized dataset cards.

    Parameters
    ----------
    model_card:
        Wrapped ``{"model_metadata": ...}`` or unwrapped normalized model card.
    dataset_cards:
        One dataset card or a sequence of dataset cards. Each card may be
        wrapped as ``{"dataset_metadata": ...}`` or supplied unwrapped.
    config:
        Parsed compatibility configuration mapping.
    semantic_mode:
        ``hybrid`` (default), ``embeddings``, ``lexical``, or ``off``.
    embedding_model:
        Local/Hugging Face sentence-transformer identifier used only when the
        selected semantic mode requires embedding fallback.
    embed_labels:
        Enables embedding-based matching for unresolved labels. Disabled by
        default because short class labels can produce false semantic matches.

    Returns
    -------
    dict
        One ``compatibility_result`` object for a single dataset, otherwise an
        ``assessments`` collection preserving input order.

    Notes
    -----
    The function is synchronous and side-effect free except that hybrid or
    embedding mode may lazily download/cache the embedding model on first use.
    """
    _validate_semantic_mode(semantic_mode)

    if not isinstance(model_card, Mapping):
        raise TypeError("model_card must be a mapping/object.")
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping/object.")

    if isinstance(dataset_cards, Mapping):
        datasets = [dataset_cards]
    elif isinstance(dataset_cards, Sequence) and not isinstance(
        dataset_cards, (str, bytes, bytearray)
    ):
        datasets = list(dataset_cards)
    else:
        raise TypeError("dataset_cards must be a mapping or a sequence of mappings.")

    if not datasets:
        raise ValueError("At least one dataset card is required.")
    if not all(isinstance(card, Mapping) for card in datasets):
        raise TypeError("Every dataset card must be a mapping/object.")

    model = unwrap(model_card, "model_metadata")
    engine = AssessmentEngine(
        config=config,
        semantic_mode=semantic_mode,
        embedding_model=embedding_model,
        embed_labels=embed_labels,
    )

    results = [
        engine.assess(model, unwrap(dataset_card, "dataset_metadata"))
        for dataset_card in datasets
    ]
    return results[0] if len(results) == 1 else {"assessments": results}


def analyze_compatibility_files(
    model_path: str | Path,
    dataset_paths: str | Path | Sequence[str | Path],
    config_path: str | Path,
    *,
    semantic_mode: str = DEFAULT_SEMANTIC_MODE,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embed_labels: bool = False,
) -> dict[str, Any]:
    """Load normalized YAML/JSON cards and return an in-memory assessment.

    This convenience adapter is useful for local development or an API whose
    request already references trusted local files. For uploaded request bodies,
    parse YAML/JSON in the API layer and call :func:`analyze_compatibility`
    directly instead.
    """
    if isinstance(dataset_paths, (str, Path)):
        normalized_paths = [Path(dataset_paths)]
    else:
        normalized_paths = [Path(path) for path in dataset_paths]

    model_card = load_file(Path(model_path))
    dataset_cards = [load_file(path) for path in normalized_paths]
    config = load_file(Path(config_path))

    return analyze_compatibility(
        model_card=model_card,
        dataset_cards=dataset_cards,
        config=config,
        semantic_mode=semantic_mode,
        embedding_model=embedding_model,
        embed_labels=embed_labels,
    )


def serialize_assessment(
    result: Mapping[str, Any],
    *,
    output_format: str = "json",
) -> str:
    """Serialize an assessment for an API response or persistence layer.

    ``output_format`` may be ``json`` or ``yaml``. This helper returns text and
    never writes a file.
    """
    normalized_format = output_format.strip().lower()
    if normalized_format == "json":
        return json.dumps(result, indent=2, ensure_ascii=False)
    if normalized_format in {"yaml", "yml"}:
        return yaml.safe_dump(
            dict(result),
            sort_keys=False,
            allow_unicode=True,
            width=100,
        )
    raise ValueError("output_format must be 'json' or 'yaml'.")

