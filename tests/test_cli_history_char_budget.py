"""Tests for the --history-char-budget CLI argument validation."""

from __future__ import annotations

import unittest
from unittest import mock

from foxnaught.__main__ import main


class HistoryCharBudgetValidationTest(unittest.TestCase):
    """Test that --history-char-budget handles zero, negative, and non-integer values."""

    def test_history_char_budget_rejects_negative_one(self) -> None:
        """--history-char-budget -1 should be rejected by argparse."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--history-char-budget", "-1"])
        self.assertEqual(ctx.exception.code, 2)

    def test_history_char_budget_rejects_large_negative(self) -> None:
        """--history-char-budget -99999 should be rejected by argparse."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--history-char-budget", "-99999"])
        self.assertEqual(ctx.exception.code, 2)

    def test_history_char_budget_accepts_zero(self) -> None:
        """--history-char-budget 0 should be accepted and converted to None."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi", "--history-char-budget", "0"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        # CLI converts 0 to None via `args.history_char_budget or None`
        self.assertIsNone(kwargs["history_char_budget"])

    def test_history_char_budget_accepts_default(self) -> None:
        """Default history_char_budget should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["history_char_budget"], 50_000)

    def test_history_char_budget_accepts_positive_value(self) -> None:
        """--history-char-budget 100000 should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi", "--history-char-budget", "100000"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["history_char_budget"], 100_000)

    def test_history_char_budget_rejects_non_integer_string(self) -> None:
        """--history-char-budget abc should be rejected by argparse."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--history-char-budget", "abc"])
        self.assertEqual(ctx.exception.code, 2)

    def test_history_char_budget_rejects_float_string(self) -> None:
        """--history-char-budget 123.45 should be rejected by argparse."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--history-char-budget", "123.45"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
