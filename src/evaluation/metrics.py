"""
Metrics computation for document extraction evaluation.

Implements field-level precision, recall, and F1 for structured extraction,
plus JSON compliance and hallucination detection.
"""

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ExtractionMetrics:
    """Container for extraction evaluation metrics."""

    # Field-level metrics
    field_precision: dict[str, float] = field(default_factory=dict)
    field_recall: dict[str, float] = field(default_factory=dict)
    field_f1: dict[str, float] = field(default_factory=dict)

    # Aggregate metrics
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float = 0.0

    # Quality metrics
    json_valid_rate: float = 0.0
    exact_match_rate: float = 0.0
    hallucination_rate: float = 0.0

    # Per-sample details (for error analysis)
    num_samples: int = 0
    failure_modes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "field_precision": self.field_precision,
            "field_recall": self.field_recall,
            "field_f1": self.field_f1,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "micro_precision": self.micro_precision,
            "micro_recall": self.micro_recall,
            "micro_f1": self.micro_f1,
            "json_valid_rate": self.json_valid_rate,
            "exact_match_rate": self.exact_match_rate,
            "hallucination_rate": self.hallucination_rate,
            "num_samples": self.num_samples,
            "failure_modes": self.failure_modes,
        }

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "EXTRACTION EVALUATION RESULTS",
            "=" * 60,
            f"Samples evaluated:    {self.num_samples}",
            f"JSON valid rate:      {self.json_valid_rate:.1%}",
            f"Exact match rate:     {self.exact_match_rate:.1%}",
            f"Hallucination rate:   {self.hallucination_rate:.1%}",
            "",
            f"Macro F1:             {self.macro_f1:.4f}",
            f"Macro Precision:      {self.macro_precision:.4f}",
            f"Macro Recall:         {self.macro_recall:.4f}",
            "",
            f"Micro F1:             {self.micro_f1:.4f}",
            f"Micro Precision:      {self.micro_precision:.4f}",
            f"Micro Recall:         {self.micro_recall:.4f}",
            "",
            "--- Per-Field F1 ---",
        ]
        for fname, f1_val in sorted(
            self.field_f1.items(), key=lambda x: x[1], reverse=True
        ):
            p = self.field_precision.get(fname, 0)
            r = self.field_recall.get(fname, 0)
            lines.append(f"  {fname:30s}  F1={f1_val:.4f}  P={p:.4f}  R={r:.4f}")

        if self.failure_modes:
            lines.append("")
            lines.append("--- Failure Modes ---")
            for mode, count in sorted(
                self.failure_modes.items(), key=lambda x: x[1], reverse=True
            ):
                lines.append(f"  {mode:30s}  {count}")

        lines.append("=" * 60)
        return "\n".join(lines)


# =============================================================================
# Core Evaluation
# =============================================================================


def compute_extraction_metrics(
    predictions: list[str],
    references: list[str],
) -> ExtractionMetrics:
    """
    Compute comprehensive extraction metrics.

    Args:
        predictions: List of model output strings (expected JSON).
        references: List of ground truth JSON strings.

    Returns:
        ExtractionMetrics with all computed metrics.
    """
    assert len(predictions) == len(references), (
        f"Length mismatch: {len(predictions)} predictions vs "
        f"{len(references)} references"
    )

    n = len(predictions)
    metrics = ExtractionMetrics(num_samples=n)

    # Track per-field TP/FP/FN for micro averaging
    field_tp: dict[str, int] = defaultdict(int)
    field_fp: dict[str, int] = defaultdict(int)
    field_fn: dict[str, int] = defaultdict(int)

    # Per-sample counters
    json_valid_count = 0
    exact_match_count = 0
    hallucination_count = 0
    failure_modes: dict[str, int] = defaultdict(int)

    for pred_str, ref_str in zip(predictions, references):
        # Parse prediction
        pred_dict = safe_parse_json(pred_str)
        ref_dict = safe_parse_json(ref_str)

        if ref_dict is None:
            logger.warning("Failed to parse reference JSON — skipping sample")
            continue

        # JSON validity
        if pred_dict is not None:
            json_valid_count += 1
        else:
            failure_modes["json_parse_error"] += 1
            pred_dict = {}  # treat as empty prediction

        # Flatten both dicts to field-level comparisons
        pred_fields = flatten_dict(pred_dict)
        ref_fields = flatten_dict(ref_dict)

        # Exact match (after normalization)
        if normalize_fields(pred_fields) == normalize_fields(ref_fields):
            exact_match_count += 1

        # Field-level matching
        all_fields = set(pred_fields.keys()) | set(ref_fields.keys())
        sample_has_hallucination = False

        for field_name in all_fields:
            pred_val = pred_fields.get(field_name)
            ref_val = ref_fields.get(field_name)

            if pred_val is not None and ref_val is not None:
                # Both present — check if match
                if values_match(pred_val, ref_val):
                    field_tp[field_name] += 1
                else:
                    field_fp[field_name] += 1
                    field_fn[field_name] += 1
                    failure_modes["value_mismatch"] += 1

            elif pred_val is not None and ref_val is None:
                # Prediction has field not in reference — hallucination
                field_fp[field_name] += 1
                sample_has_hallucination = True
                failure_modes["hallucination"] += 1

            elif pred_val is None and ref_val is not None:
                # Missing from prediction — omission
                field_fn[field_name] += 1
                failure_modes["omission"] += 1

        if sample_has_hallucination:
            hallucination_count += 1

    # --- Compute aggregate metrics ---
    metrics.json_valid_rate = json_valid_count / n if n > 0 else 0
    metrics.exact_match_rate = exact_match_count / n if n > 0 else 0
    metrics.hallucination_rate = hallucination_count / n if n > 0 else 0
    metrics.failure_modes = dict(failure_modes)

    # Per-field metrics
    all_field_names = set(field_tp.keys()) | set(field_fp.keys()) | set(field_fn.keys())
    for fname in all_field_names:
        tp = field_tp[fname]
        fp = field_fp[fname]
        fn = field_fn[fname]

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        metrics.field_precision[fname] = p
        metrics.field_recall[fname] = r
        metrics.field_f1[fname] = f1

    # Macro average
    if metrics.field_f1:
        metrics.macro_precision = sum(metrics.field_precision.values()) / len(
            metrics.field_precision
        )
        metrics.macro_recall = sum(metrics.field_recall.values()) / len(
            metrics.field_recall
        )
        metrics.macro_f1 = sum(metrics.field_f1.values()) / len(metrics.field_f1)

    # Micro average
    total_tp = sum(field_tp.values())
    total_fp = sum(field_fp.values())
    total_fn = sum(field_fn.values())

    metrics.micro_precision = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    )
    metrics.micro_recall = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    )
    metrics.micro_f1 = (
        2 * metrics.micro_precision * metrics.micro_recall
        / (metrics.micro_precision + metrics.micro_recall)
        if (metrics.micro_precision + metrics.micro_recall) > 0
        else 0.0
    )

    return metrics


# =============================================================================
# Utility Functions
# =============================================================================


def safe_parse_json(text: str) -> dict | None:
    """
    Attempt to parse JSON from model output, handling common issues.

    Handles: markdown code blocks, trailing text after JSON, extra whitespace.
    """
    if not text or not text.strip():
        return None

    # Strip markdown code blocks
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the text
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        try:
            return json.loads(text[brace_start : brace_end + 1])
        except json.JSONDecodeError:
            pass

    return None


def flatten_dict(
    d: dict,
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, str]:
    """
    Flatten a nested dict into dot-separated keys with string values.

    Example:
        {"merchant": {"name": "Starbucks"}} → {"merchant.name": "Starbucks"}
        {"items": [{"description": "Latte"}]} → {"items.0.description": "Latte"}
    """
    items: dict[str, str] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k

        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    items.update(flatten_dict(item, f"{new_key}.{i}", sep=sep))
                else:
                    items[f"{new_key}.{i}"] = str(item)
        else:
            items[new_key] = str(v) if v is not None else ""

    return items


def normalize_fields(fields: dict[str, str]) -> dict[str, str]:
    """Normalize field values for comparison."""
    normalized = {}
    for k, v in fields.items():
        v = v.strip().lower()
        # Normalize numeric values
        v = re.sub(r"[$€£¥]", "", v)
        v = v.replace(",", "")
        try:
            num = float(v)
            v = f"{num:.2f}"
        except ValueError:
            pass
        # Normalize whitespace
        v = re.sub(r"\s+", " ", v)
        normalized[k] = v
    return normalized


def values_match(pred: str, ref: str, tolerance: float = 0.01) -> bool:
    """
    Check if predicted value matches reference, with normalization.

    Handles numeric tolerance and string normalization.
    """
    pred_norm = pred.strip().lower()
    ref_norm = ref.strip().lower()

    # Direct string match
    if pred_norm == ref_norm:
        return True

    # Numeric comparison with tolerance
    try:
        pred_num = float(re.sub(r"[,$€£¥]", "", pred_norm))
        ref_num = float(re.sub(r"[,$€£¥]", "", ref_norm))
        return abs(pred_num - ref_num) <= tolerance
    except ValueError:
        pass

    # Fuzzy string match (handle minor OCR-like differences)
    pred_clean = re.sub(r"[^a-z0-9]", "", pred_norm)
    ref_clean = re.sub(r"[^a-z0-9]", "", ref_norm)
    if pred_clean == ref_clean and pred_clean:
        return True

    return False
