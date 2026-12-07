"""Additional edge case tests for the HTTP API server."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from foxnaught.agent import Agent
from foxnaught.server import make_server
from tests.test_server import make_agent


class ServerEdgeCaseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.servers = []
        self.base = self.start_server(make_server(make_agent()))

    def start_server(self, server):
        self.servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}"

    def tearDown(self) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def request(self, base: str, payload: dict | None = None, raw: bytes | None = None):
        data = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None
        )
        request = urllib.request.Request(
            base + "/chat",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_chat_with_null_message_field(self) -> None:
        """Test that a null message field is rejected with 400."""
        status, payload = self.request(self.base, {"message": None})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_chat_with_missing_message_field(self) -> None:
        """Test that a missing message field is rejected with 400."""
        status, payload = self.request(self.base, {"other": "value"})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_chat_with_number_message_field(self) -> None:
        """Test that a non-string (number) message field is rejected with 400."""
        status, payload = self.request(self.base, {"message": 123})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_chat_with_boolean_message_field(self) -> None:
        """Test that a non-string (boolean) message field is rejected with 400."""
        status, payload = self.request(self.base, {"message": True})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_chat_with_empty_object_body(self) -> None:
        """Test that an empty object body is rejected with 400."""
        status, payload = self.request(self.base, raw=b"{}")
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_chat_with_whitespace_only_message(self) -> None:
        """Test that a whitespace-only message is rejected with 400."""
        status, payload = self.request(self.base, {"message": "   \t\n   "})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])


if __name__ == "__main__":
    unittest.main()
