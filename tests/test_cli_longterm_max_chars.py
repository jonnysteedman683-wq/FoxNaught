"""Tests for the --longterm-max-chars CLI argument validation."""

from __future__ import annotations

import unittest
from unittest import mock

from foxnaught.__main__ import main


class LongtermMaxCharsValidationTest(unittest.TestCase):
    """Test that --longterm-max-chars rejects negative values."""

    def test_longterm_max_chars_rejects_negative_one(self) -> None:
        """--longterm-max-chars -1 should be rejected."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--longterm-max-chars", "-1"])
        self.assertEqual(ctx.exception.code, 2)

    def test_longterm_max_chars_rejects_large_negative(self) -> None:
        """--longterm-max-chars -9999 should be rejected."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--longterm-max-chars", "-9999"])
        self.assertEqual(ctx.exception.code, 2)

    def test_longterm_max_chars_accepts_zero(self) -> None:
        """--longterm-max-chars 0 should be accepted (converted to None)."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi", "--longterm-max-chars", "0"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        # CLI converts 0 to None via `args.longterm_max_chars or None`
        self.assertIsNone(kwargs["longterm_max_chars"])

    def test_longterm_max_chars_accepts_default(self) -> None:
        """Default longterm_max_chars should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["longterm_max_chars"], 20_000)

    def test_longterm_max_chars_accepts_positive_value(self) -> None:
        """--longterm-max-chars 10000 should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi", "--longterm-max-chars", "10000"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["longterm_max_chars"], 10000)


if __name__ == "__main__":
    unittest.main()
