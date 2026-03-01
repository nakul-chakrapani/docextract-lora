"""Tests for the metrics module."""

import json
import pytest
from src.evaluation.metrics import (
    compute_extraction_metrics,
    flatten_dict,
    normalize_fields,
    safe_parse_json,
    values_match,
)


class TestSafeParseJson:
    """Tests for JSON parsing with error recovery."""

    def test_valid_json(self):
        result = safe_parse_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_in_markdown_block(self):
        text = '```json\n{"key": "value"}\n```'
        result = safe_parse_json(text)
        assert result == {"key": "value"}

    def test_json_with_trailing_text(self):
        text = '{"key": "value"}\n\nSome explanation text here.'
        result = safe_parse_json(text)
        assert result == {"key": "value"}

    def test_empty_string(self):
        assert safe_parse_json("") is None
        assert safe_parse_json("   ") is None

    def test_invalid_json(self):
        assert safe_parse_json("not json at all") is None

    def test_nested_json(self):
        text = '{"merchant": {"name": "Store", "address": "123 Main St"}}'
        result = safe_parse_json(text)
        assert result["merchant"]["name"] == "Store"


class TestFlattenDict:
    """Tests for dict flattening."""

    def test_simple_dict(self):
        d = {"a": "1", "b": "2"}
        result = flatten_dict(d)
        assert result == {"a": "1", "b": "2"}

    def test_nested_dict(self):
        d = {"merchant": {"name": "Store", "phone": "555-1234"}}
        result = flatten_dict(d)
        assert result == {
            "merchant.name": "Store",
            "merchant.phone": "555-1234",
        }

    def test_list_of_dicts(self):
        d = {
            "items": [
                {"description": "Coffee", "price": "3.50"},
                {"description": "Muffin", "price": "2.00"},
            ]
        }
        result = flatten_dict(d)
        assert result["items.0.description"] == "Coffee"
        assert result["items.1.price"] == "2.00"

    def test_empty_dict(self):
        assert flatten_dict({}) == {}


class TestValuesMatch:
    """Tests for value matching with normalization."""

    def test_exact_match(self):
        assert values_match("Starbucks", "Starbucks")

    def test_case_insensitive(self):
        assert values_match("STARBUCKS", "starbucks")

    def test_numeric_match(self):
        assert values_match("12.50", "$12.50")

    def test_numeric_tolerance(self):
        assert values_match("12.50", "12.51", tolerance=0.02)
        assert not values_match("12.50", "13.00", tolerance=0.01)

    def test_whitespace_normalization(self):
        assert values_match("  Store  ", "Store")

    def test_currency_symbols(self):
        assert values_match("$25.00", "25.00")
        assert values_match("€15.50", "15.50")


class TestComputeExtractionMetrics:
    """Integration tests for the full metrics pipeline."""

    def test_perfect_predictions(self):
        pred = '{"merchant": {"name": "Store"}, "totals": {"total": 10.00}}'
        ref = pred
        metrics = compute_extraction_metrics([pred], [ref])
        assert metrics.json_valid_rate == 1.0
        assert metrics.micro_f1 > 0.9

    def test_empty_prediction(self):
        pred = "{}"
        ref = '{"merchant": {"name": "Store"}}'
        metrics = compute_extraction_metrics([pred], [ref])
        assert metrics.micro_recall == 0.0

    def test_hallucination_detection(self):
        pred = '{"merchant": {"name": "Store"}, "extra_field": "hallucinated"}'
        ref = '{"merchant": {"name": "Store"}}'
        metrics = compute_extraction_metrics([pred], [ref])
        assert metrics.hallucination_rate > 0

    def test_invalid_json_prediction(self):
        pred = "not valid json"
        ref = '{"merchant": {"name": "Store"}}'
        metrics = compute_extraction_metrics([pred], [ref])
        assert metrics.json_valid_rate == 0.0
        assert "json_parse_error" in metrics.failure_modes
