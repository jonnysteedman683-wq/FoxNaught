"""Minimal unit tests for CLI --history-limit argument parsing and handling."""

from __future__ import annotations

import unittest
from unittest import mock

from foxnaught.__main__ import main


class HistoryLimitParsingTest(unittest.TestCase):
    def test_negative_history_limit_parsed_as_int_and_passed_through(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            result = main(argv=["--one-shot", "hi", "--history-limit", "-5"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        # argparse will parse "-5" as int -5; it is passed through to Agent.
        self.assertEqual(kwargs["history_limit"], -5)

    def test_non_integer_history_limit_causes_parse_error(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent"),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main(argv=["--one-shot", "hi", "--history-limit", "abc"])
        self.assertEqual(ctx.exception.code, 2)

    def test_float_history_limit_causes_parse_error(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent"),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main(argv=["--one-shot", "hi", "--history-limit", "3.14"])
        self.assertEqual(ctx.exception.code, 2)


class HistoryLimitAgentUsageTest(unittest.TestCase):
    def test_agent_handles_zero_history_limit(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            result = main(argv=["--one-shot", "hi", "--history-limit", "0"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertIsNone(kwargs["history_limit"])  # CLI converts 0 to None

    def test_agent_handles_negative_history_limit(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            result = main(argv=["--one-shot", "hi", "--history-limit", "-1"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["history_limit"], -1)  # passed through as -1

    def test_agent_handles_large_history_limit(self) -> None:
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "ok"
            result = main(argv=["--one-shot", "hi", "--history-limit", "999999"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["history_limit"], 999999)


if __name__ == "__main__":
    unittest.main()
