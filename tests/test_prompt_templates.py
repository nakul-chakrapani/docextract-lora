"""Tests for prompt templates."""

import json
import pytest
from src.data.prompt_templates import (
    format_training_prompt,
    format_inference_prompt,
    format_few_shot_prompt,
    cord_annotation_to_target,
)


class TestFormatTrainingPrompt:
    """Tests for training prompt formatting."""

    def test_contains_ocr_text(self):
        prompt = format_training_prompt("Receipt text here", '{"key": "val"}')
        assert "Receipt text here" in prompt

    def test_contains_target(self):
        target = '{"merchant": {"name": "Store"}}'
        prompt = format_training_prompt("OCR text", target)
        assert target in prompt

    def test_has_instruction_tags(self):
        prompt = format_training_prompt("text", "{}")
        assert "[INST]" in prompt
        assert "[/INST]" in prompt

    def test_has_eos_token(self):
        prompt = format_training_prompt("text", "{}")
        assert "</s>" in prompt


class TestFormatInferencePrompt:
    """Tests for inference prompt formatting."""

    def test_contains_ocr_text(self):
        prompt = format_inference_prompt("Receipt text here")
        assert "Receipt text here" in prompt

    def test_no_target(self):
        prompt = format_inference_prompt("text")
        # Should end with [/INST] and no target after it
        assert prompt.endswith("[/INST]")

    def test_contains_schema(self):
        prompt = format_inference_prompt("text")
        assert "merchant" in prompt
        assert "items" in prompt


class TestFormatFewShotPrompt:
    """Tests for few-shot prompt formatting."""

    def test_includes_examples(self):
        examples = [
            {"ocr_text": "Example 1 text", "target_json": '{"key": "val1"}'},
            {"ocr_text": "Example 2 text", "target_json": '{"key": "val2"}'},
        ]
        prompt = format_few_shot_prompt("Target text", examples)
        assert "Example 1" in prompt
        assert "Example 2" in prompt
        assert "Target text" in prompt

    def test_example_numbering(self):
        examples = [
            {"ocr_text": "E1", "target_json": "{}"},
            {"ocr_text": "E2", "target_json": "{}"},
        ]
        prompt = format_few_shot_prompt("Target", examples)
        assert "Example 1" in prompt
        assert "Example 2" in prompt


class TestCordAnnotationToTarget:
    """Tests for CORD annotation conversion."""

    def test_empty_annotation(self):
        result = cord_annotation_to_target({})
        assert result == {}

    def test_menu_items(self):
        annotation = {
            "menu": [
                {"nm": "Latte", "price": "4.50"},
                {"nm": "Muffin", "price": "3.00"},
            ]
        }
        result = cord_annotation_to_target(annotation)
        assert "items" in result
        assert len(result["items"]) == 2
        assert result["items"][0]["description"] == "Latte"

    def test_totals(self):
        annotation = {
            "total": [{"total_price": "15.00"}],
            "sub_total": [{"subtotal_price": "13.50"}],
        }
        result = cord_annotation_to_target(annotation)
        assert "totals" in result
        assert result["totals"]["total"] == 15.00
        assert result["totals"]["subtotal"] == 13.50
