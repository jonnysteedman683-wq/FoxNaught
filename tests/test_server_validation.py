"""Tests for HTTP API request validation edge cases.

These tests verify that malformed requests to the HTTP API are rejected
with appropriate 400 responses and error messages. All validation is
performed by foxnaught/server.py; no production code changes are needed.
"""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from foxnaught.server import make_server
from tests.test_server import make_agent


class ValidationTest(unittest.TestCase):
    """Test HTTP API request validation for malformed inputs."""

    def setUp(self) -> None:
        self.server = make_server(make_agent())
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)

    def request(self, payload: dict | None = None, raw: bytes | None = None):
        data = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None
        )
        request = urllib.request.Request(
            self.base + "/chat",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_missing_message_field(self) -> None:
        """Request body is an empty object; message field is missing."""
        status, payload = self.request({})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_null_message_field(self) -> None:
        """Message field explicitly set to null."""
        status, payload = self.request({"message": None})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_non_string_message_number(self) -> None:
        """Message field is a number."""
        status, payload = self.request({"message": 123})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_non_string_message_boolean(self) -> None:
        """Message field is a boolean."""
        status, payload = self.request({"message": True})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_non_string_message_array(self) -> None:
        """Message field is an array."""
        status, payload = self.request({"message": ["hi"]})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_non_string_message_object(self) -> None:
        """Message field is an object."""
        status, payload = self.request({"message": {"text": "hi"}})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_whitespace_only_message(self) -> None:
        """Message contains only whitespace characters."""
        status, payload = self.request({"message": "   \n\t  "})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_empty_object_body(self) -> None:
        """Request body is an empty JSON object."""
        status, payload = self.request({})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"])

    def test_unknown_top_level_fields_ignored(self) -> None:
        """Unknown fields in request body are silently ignored."""
        # This is acceptable behavior - unknown fields don't cause errors
        status, payload = self.request({
            "message": "hi",
            "unknown_field": "ignored",
            "another_unknown": 123
        })
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"reply": "ok"})


if __name__ == "__main__":
    unittest.main()
