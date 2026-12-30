"""Tests for built-in tools other than calculate.

Verifies exact behavior for edge cases and invalid inputs.
"""

import re
from datetime import datetime, timezone

from foxnaught.builtins import now_utc


class TestNowUTCEdgeCases:
    """Test now_utc() behavior for edge cases and invalid inputs."""

    def test_valid_utc_input(self):
        """Valid 'UTC' input should return ISO format datetime."""
        result = now_utc("UTC")
        # Should be in ISO format like "2026-12-20T12:34:56.789123+00:00"
        assert isinstance(result, str)
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$", result)
        # Verify it's a valid datetime
        dt = datetime.fromisoformat(result)
        assert dt.tzinfo == timezone.utc

    def test_none_input(self):
        """None input should return error."""
        result = now_utc(None)  # type: ignore
        assert result == "Error: only the UTC timezone is supported"

    def test_empty_string_input(self):
        """Empty string input should return error."""
        result = now_utc("")
        assert result == "Error: only the UTC timezone is supported"

    def test_whitespace_only_input(self):
        """Whitespace-only input should return error."""
        result = now_utc(" ")
        assert result == "Error: only the UTC timezone is supported"

    def test_case_variations(self):
        """Case variations should return error."""
        for variant in ["utc", "Utc", "UTC ", " UTC", "utc ", " Utc "]:
            result = now_utc(variant)
            assert result == "Error: only the UTC timezone is supported", f"Failed for input: {variant!r}"

    def test_wrong_type_int(self):
        """Integer input should return error."""
        result = now_utc(0)  # type: ignore
        assert result == "Error: only the UTC timezone is supported"

    def test_wrong_type_float(self):
        """Float input should return error."""
        result = now_utc(3.14)  # type: ignore
        assert result == "Error: only the UTC timezone is supported"

    def test_wrong_type_list(self):
        """List input should return error."""
        result = now_utc(["UTC"])  # type: ignore
        assert result == "Error: only the UTC timezone is supported"

    def test_wrong_type_dict(self):
        """Dict input should return error."""
        result = now_utc({"timezone": "UTC"})  # type: ignore
        assert result == "Error: only the UTC timezone is supported"

    def test_default_parameter(self):
        """Default parameter (no argument) should work."""
        result = now_utc()
        assert isinstance(result, str)
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$", result)
