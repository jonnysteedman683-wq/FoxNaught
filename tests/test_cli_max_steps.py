"""Tests for the --max-steps CLI argument validation."""

from __future__ import annotations

import unittest
from unittest import mock

from foxnaught.__main__ import main


class MaxStepsValidationTest(unittest.TestCase):
    """Test that --max-steps rejects zero and negative values."""

    def test_max_steps_rejects_zero(self) -> None:
        """--max-steps 0 should be rejected."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--max-steps", "0"])
        self.assertEqual(ctx.exception.code, 2)

    def test_max_steps_rejects_negative_one(self) -> None:
        """--max-steps -1 should be rejected."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--max-steps", "-1"])
        self.assertEqual(ctx.exception.code, 2)

    def test_max_steps_rejects_large_negative(self) -> None:
        """--max-steps -9999 should be rejected."""
        with self.assertRaises(SystemExit) as ctx:
            main(argv=["--one-shot", "hi", "--max-steps", "-9999"])
        self.assertEqual(ctx.exception.code, 2)

    def test_max_steps_accepts_positive_one(self) -> None:
        """--max-steps 1 should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi", "--max-steps", "1"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["max_steps"], 1)

    def test_max_steps_accepts_default(self) -> None:
        """Default max_steps should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["max_steps"], 16)

    def test_max_steps_accepts_large_value(self) -> None:
        """--max-steps 100 should be accepted."""
        with (
            mock.patch("foxnaught.__main__.MistralClient"),
            mock.patch("foxnaught.__main__.Agent") as agent_cls,
        ):
            agent_cls.return_value.run_turn.return_value = "hello"
            result = main(argv=["--one-shot", "hi", "--max-steps", "100"])
        self.assertEqual(result, 0)
        _, kwargs = agent_cls.call_args
        self.assertEqual(kwargs["max_steps"], 100)


class AgentMaxStepsValidationTest(unittest.TestCase):
    """Test that Agent rejects zero and negative max_steps in __init__."""

    def test_agent_rejects_zero_max_steps(self) -> None:
        """Agent should reject max_steps=0."""
        from foxnaught.agent import Agent
        from foxnaught.client import MistralClient
        from foxnaught.tools import ToolRegistry

        client = mock.create_autospec(MistralClient, instance=True)
        registry = ToolRegistry()
        
        with self.assertRaises(ValueError) as ctx:
            Agent(client, registry, max_steps=0)
        self.assertIn("max_steps must be a positive integer", str(ctx.exception))

    def test_agent_rejects_negative_max_steps(self) -> None:
        """Agent should reject max_steps=-5."""
        from foxnaught.agent import Agent
        from foxnaught.client import MistralClient
        from foxnaught.tools import ToolRegistry

        client = mock.create_autospec(MistralClient, instance=True)
        registry = ToolRegistry()
        
        with self.assertRaises(ValueError) as ctx:
            Agent(client, registry, max_steps=-5)
        self.assertIn("max_steps must be a positive integer", str(ctx.exception))

    def test_agent_rejects_negative_one_max_steps(self) -> None:
        """Agent should reject max_steps=-1."""
        from foxnaught.agent import Agent
        from foxnaught.client import MistralClient
        from foxnaught.tools import ToolRegistry

        client = mock.create_autospec(MistralClient, instance=True)
        registry = ToolRegistry()
        
        with self.assertRaises(ValueError) as ctx:
            Agent(client, registry, max_steps=-1)
        self.assertIn("max_steps must be a positive integer", str(ctx.exception))

    def test_agent_accepts_positive_max_steps(self) -> None:
        """Agent should accept max_steps=1."""
        from foxnaught.agent import Agent
        from foxnaught.client import MistralClient
        from foxnaught.tools import ToolRegistry

        client = mock.create_autospec(MistralClient, instance=True)
        registry = ToolRegistry()
        
        # Should not raise
        agent = Agent(client, registry, max_steps=1)
        self.assertEqual(agent.max_steps, 1)

    def test_agent_accepts_default_max_steps(self) -> None:
        """Agent should accept default max_steps."""
        from foxnaught.agent import Agent
        from foxnaught.client import MistralClient
        from foxnaught.tools import ToolRegistry

        client = mock.create_autospec(MistralClient, instance=True)
        registry = ToolRegistry()
        
        # Should not raise
        agent = Agent(client, registry)
        self.assertEqual(agent.max_steps, 16)

    def test_agent_accepts_large_max_steps(self) -> None:
        """Agent should accept large max_steps."""
        from foxnaught.agent import Agent
        from foxnaught.client import MistralClient
        from foxnaught.tools import ToolRegistry

        client = mock.create_autospec(MistralClient, instance=True)
        registry = ToolRegistry()
        
        # Should not raise
        agent = Agent(client, registry, max_steps=1000)
        self.assertEqual(agent.max_steps, 1000)


if __name__ == "__main__":
    unittest.main()
