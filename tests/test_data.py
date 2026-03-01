"""Tests for data loading and processing."""

import pytest
from src.data.prompt_templates import _parse_number


class TestParseNumber:
    """Tests for numeric parsing from OCR text."""

    def test_simple_float(self):
        assert _parse_number("12.50") == 12.50

    def test_with_dollar_sign(self):
        assert _parse_number("$12.50") == 12.50

    def test_with_comma(self):
        assert _parse_number("1,234.56") == 1234.56

    def test_with_euro(self):
        assert _parse_number("€15.00") == 15.00

    def test_integer(self):
        assert _parse_number("42") == 42.0

    def test_non_numeric(self):
        result = _parse_number("not a number")
        assert isinstance(result, str)
        assert result == "not a number"

    def test_whitespace(self):
        assert _parse_number("  12.50  ") == 12.50
