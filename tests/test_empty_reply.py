"""An empty final reply must never be kept in a form the API rejects.

Mistral answers HTTP 400 ("Assistant message must have either content or
tool_calls") when history holds an assistant message with neither. One empty
reply saved to agent memory made every later Agent workflow run fail, because
each run restores the memory of the last successful run.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

EMPTY_REPLY_PLACEHOLDER = "(no reply)"
from foxnaught.agent import Agent, load_history, save_history
from foxnaught.builtins import register_defaults
from foxnaught.client import ChatResponse, Message, MistralClient, StreamEvent
from foxnaught.tools import ToolRegistry


def make_agent() -> Agent:
    registry = ToolRegistry()
    register_defaults(registry)
    client = mock.create_autospec(MistralClient, instance=True)
    return Agent(client, registry)


def assert_sendable(test: unittest.TestCase, history: list[Message]) -> None:
    for message in history:
        if message.role == "assistant":
            payload = message.to_dict()
            test.assertTrue(
                payload.get("content") or payload.get("tool_calls"),
                f"assistant message with neither content nor tool_calls: {payload}",
            )


class EmptyFinalReplyTest(unittest.TestCase):
    def test_run_turn_stores_placeholder_for_empty_reply(self) -> None:
        for empty in (None, ""):
            with self.subTest(content=empty):
                agent = make_agent()
                agent.client.chat.return_value = ChatResponse(
                    message=Message(role="assistant", content=empty)
                )
                self.assertEqual(agent.run_turn("hi"), "")
                self.assertEqual(agent.history[-1].role, "assistant")
                self.assertEqual(agent.history[-1].content, EMPTY_REPLY_PLACEHOLDER)
                assert_sendable(self, agent.history)

    def test_run_turn_keeps_non_empty_reply_unchanged(self) -> None:
        agent = make_agent()
        agent.client.chat.return_value = ChatResponse(
            message=Message(role="assistant", content="done")
        )
        self.assertEqual(agent.run_turn("hi"), "done")
        self.assertEqual(agent.history[-1].content, "done")

    def test_stream_stores_placeholder_for_empty_reply(self) -> None:
        agent = make_agent()
        agent.client.chat_stream.return_value = [
            StreamEvent(delta={"role": "assistant"}, finish_reason="stop")
        ]
        seen: list[str] = []
        self.assertEqual(agent.run_turn_stream("hi", on_delta=seen.append), "")
        self.assertEqual(seen, [])
        self.assertEqual(agent.history[-1].content, EMPTY_REPLY_PLACEHOLDER)
        assert_sendable(self, agent.history)

    def test_empty_reply_round_trips_through_memory(self) -> None:
        agent = make_agent()
        agent.client.chat.return_value = ChatResponse(message=Message(role="assistant"))
        agent.run_turn("hi")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memory.json")
            save_history(agent, path)
            reloaded = make_agent()
            load_history(reloaded, path)
        assert_sendable(self, reloaded.history)


class PoisonedMemoryRepairTest(unittest.TestCase):
    def test_load_history_repairs_empty_assistant_messages(self) -> None:
        data = {
            "runs": 3,
            "last_report_run": 0,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "review the repo"},
                {"role": "assistant"},
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "and again"},
                {"role": "assistant", "content": "fine"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memory.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            agent = make_agent()
            load_history(agent, path)
        assert_sendable(self, agent.history)
        contents = [m.content for m in agent.history if m.role == "assistant"]
        self.assertEqual(contents, [EMPTY_REPLY_PLACEHOLDER, EMPTY_REPLY_PLACEHOLDER, "fine"])
        self.assertEqual(agent.runs, 3)

    def test_load_history_keeps_tool_call_messages_without_content(self) -> None:
        call = {"id": "c1", "type": "function", "function": {"name": "now_utc", "arguments": "{}"}}
        data = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "time?"},
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "name": "now_utc", "tool_call_id": "c1", "content": "12:00"},
            {"role": "assistant", "content": "noon"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memory.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            agent = make_agent()
            load_history(agent, path)
        self.assertIsNone(agent.history[2].content)
        self.assertEqual(agent.history[2].tool_calls, [call])


if __name__ == "__main__":
    unittest.main()
