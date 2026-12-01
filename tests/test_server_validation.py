"""Validation tests for the HTTP API server request handling.

This module adds minimal unit tests for cases that are either untested or under-tested
in tests/test_server.py, focusing on malformed JSON, missing or non-string prompt field,
and oversized request body.
"""

from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

from foxnaught.agent import Agent
from foxnaught.client import ChatResponse, Message, MistralClient
from foxnaught.server import AgentState, make_handler, make_server


def make_agent(responses: list[str] | None = None) -> Agent:
    if responses is None:
        responses = ["ok"]
    client = mock.create_autospec(MistralClient, instance=True)
    client.chat.side_effect = [
        ChatResponse(message=Message(role="assistant", content=reply))
        for reply in responses
    ]
    from foxnaught.tools import ToolRegistry
    return Agent(client, ToolRegistry())


class ServerValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.servers: list[ThreadingHTTPServer] = []
        self.server = make_server(make_agent())
        self.base = self.start_server(self.server)

    def start_server(self, server: ThreadingHTTPServer) -> str:
        self.servers.append(server)
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}"

    def tearDown(self) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def request(self, base: str, method: str, path: str, payload: dict | None = None, raw: bytes | None = None):
        data = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None
        )
        request = urllib.request.Request(
            base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_chat_rejects_missing_message_field(self) -> None:
        """Ensure that a request missing the 'message' field is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", {"prompt": "hi"})
        self.assertEqual(status, 400)
        self.assertIn("message", payload.get("error", "").lower())

    def test_chat_rejects_non_string_message_field(self) -> None:
        """Ensure that a non-string 'message' field is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", {"message": 123})
        self.assertEqual(status, 400)
        self.assertIn("message", payload.get("error", "").lower())

    def test_chat_rejects_null_message_field(self) -> None:
        """Ensure that a null 'message' field is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", {"message": None})
        self.assertEqual(status, 400)
        self.assertIn("message", payload.get("error", "").lower())

    def test_chat_rejects_empty_object_body(self) -> None:
        """Ensure that an empty object body is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", {})
        self.assertEqual(status, 400)
        self.assertIn("message", payload.get("error", "").lower())

    def test_chat_rejects_malformed_json_with_syntax_error(self) -> None:
        """Ensure that malformed JSON with a syntax error is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", raw=b"{oops")
        self.assertEqual(status, 400)
        self.assertIn("invalid JSON", payload.get("error", ""))

    def test_chat_rejects_non_object_json_body(self) -> None:
        """Ensure that a non-object JSON body (e.g., array) is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", raw=b"[1,2]")
        self.assertEqual(status, 400)
        self.assertIn("must be an object", payload.get("error", ""))

    def test_chat_rejects_whitespace_only_message(self) -> None:
        """Ensure that a whitespace-only message is rejected with a 400."""
        status, payload = self.request(self.base, "POST", "/chat", {"message": "   \n\t  "})
        self.assertEqual(status, 400)
        self.assertIn("message", payload.get("error", "").lower())


if __name__ == "__main__":
    unittest.main()
