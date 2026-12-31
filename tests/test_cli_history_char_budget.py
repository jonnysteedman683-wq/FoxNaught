"""Minimal unit tests for CLI --history-char-budget argument parsing and handling."""

from __future__ import annotations

import unittest
from unittest import mock

from foxnaught.__main__ import main


class HistoryCharBudgetParsingTest(unittest.TestCase):
    def test_negative_history_char_budget_parsed_as_int_and_causes_error(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            with self.assertRaises(SystemExit) as ctx:
                main(argv=["--one-shot", "hi", "--history-char-budget", "-5"])
        self.assertEqual(ctx.exception.code, 2)

    def test_non_integer_history_char_budget_causes_parse_error(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent"),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main(argv=["--one-shot", "hi", "--history-char-budget", "abc"])
        self.assertEqual(ctx.exception.code, 2)

    def test_float_history_char_budget_causes_parse_error(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent"),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main(argv=["--one-shot", "hi", "--history-char-budget", "3.14"])
        self.assertEqual(ctx.exception.code, 2)


class HistoryCharBudgetAgentUsageTest(unittest.TestCase):
    def test_agent_handles_zero_history_char_budget(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            result = main(argv=["--one-shot", "hi", "--history-char-budget", "0"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertIsNone(kwargs["history_char_budget"])  # CLI converts 0 to None

    def test_agent_handles_large_history_char_budget(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            result = main(argv=["--one-shot", "hi", "--history-char-budget", "999999"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["history_char_budget"], 999999)


if __name__ == "__main__":
    unittest.main()
