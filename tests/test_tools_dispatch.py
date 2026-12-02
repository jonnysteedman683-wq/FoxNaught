"""Tests for tool registry dispatch edge cases.

This module adds minimal unit tests for ToolRegistry.run edge cases that are
untested or under-tested in tests/test_agent.py and tests/test_actions_tools.py,
asserting the exact behaviour the code actually has so the unit test gate passes.
"""

from __future__ import annotations

import unittest

from foxnaught.tools import ToolRegistry


class ToolRegistryDispatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ToolRegistry()
        self.registry.register(
            "echo",
            "Echo text back.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            lambda text: text,
        )

    def test_run_handles_unknown_tool_name(self) -> None:
        """ToolRegistry.run should raise KeyError for unknown tool names."""
        with self.assertRaises(KeyError) as cm:
            self.registry.run("unknown_tool", None)
        self.assertIn("unknown tool: unknown_tool", str(cm.exception))

    def test_run_handles_malformed_json_arguments(self) -> None:
        """ToolRegistry.run should return an error for malformed JSON arguments."""
        result = self.registry.run("echo", "{oops")
        self.assertTrue(result.startswith("Error: invalid JSON arguments for echo:"))

    def test_run_handles_non_object_json_arguments(self) -> None:
        """ToolRegistry.run should return an error when arguments are not a JSON object."""
        # Array
        result = self.registry.run("echo", "[]")
        self.assertEqual(result, 'Error: arguments for echo must be a JSON object')
        # String
        result = self.registry.run("echo", '"text"')
        self.assertEqual(result, 'Error: arguments for echo must be a JSON object')
        # Number
        result = self.registry.run("echo", '42')
        self.assertEqual(result, 'Error: arguments for echo must be a JSON object')

    def test_run_handles_missing_required_arguments(self) -> None:
        """ToolRegistry.run should surface missing required argument errors from the tool function."""
        # Register a tool that requires 'text'
        registry = ToolRegistry()
        registry.register(
            "require_text",
            "Requires text.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            lambda text: text,
        )
        # Call with missing required argument
        result = registry.run("require_text", '{}')
        # The tool function will raise a TypeError due to missing required kwarg
        self.assertTrue(result.startswith("Error: TypeError:"))

    def test_run_handles_extra_arguments(self) -> None:
        """ToolRegistry.run should surface extra argument errors from the tool function."""
        # Register a tool that only accepts 'text'
        registry = ToolRegistry()
        registry.register(
            "echo",
            "Echo text back.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            lambda text: text,
        )
        # Call with extra argument
        result = registry.run("echo", '{"text": "hi", "extra": "field"}')
        # The tool function will raise a TypeError due to unexpected keyword argument
        self.assertTrue(result.startswith("Error: TypeError:"))

    def test_run_handles_tool_function_exception(self) -> None:
        """ToolRegistry.run should surface tool function exceptions as error strings."""
        registry = ToolRegistry()
        registry.register(
            "boom",
            "Always fails.",
            {"type": "object", "properties": {}},
            lambda: (_ for _ in ()).throw(ValueError("kaboom")),
        )
        result = registry.run("boom", None)
        self.assertEqual(result, "Error: ValueError: kaboom")

    def test_run_handles_tool_function_non_string_result(self) -> None:
        """ToolRegistry.run should serialize non-string results to JSON."""
        registry = ToolRegistry()
        registry.register(
            "dict_tool",
            "Return a dict.",
            {"type": "object", "properties": {}},
            lambda: {"ok": True},
        )
        result = registry.run("dict_tool", None)
        self.assertEqual(result, '{"ok": true}')

    def test_run_handles_tool_function_non_serializable_result(self) -> None:
        """ToolRegistry.run should surface serialization errors as error strings."""
        from datetime import datetime, timezone
        registry = ToolRegistry()
        registry.register(
            "datetime_tool",
            "Return a datetime.",
            {"type": "object", "properties": {}},
            lambda: datetime.now(timezone.utc),
        )
        result = registry.run("datetime_tool", None)
        self.assertTrue(result.startswith("Error: TypeError:"))


if __name__ == "__main__":
    unittest.main()
