"""Focused tests for HTTP /chat endpoint handling of malformed and invalid inputs.

This module tests that the /chat endpoint properly rejects:
- Malformed JSON bodies
- Non-object JSON bodies  
- Missing message field
- Non-string message field
- Null message field
- Empty object body
- Whitespace-only message

All cases should return 4xx responses, never crash or return 2xx/5xx.
"""

import json
import threading
import unittest
import urllib.error
import urllib.request

from foxnaught.agent import Agent
from foxnaught.client import ChatResponse, Message, MistralClient
from foxnaught.server import make_server


def make_agent() -> Agent:
    client = unittest.mock.create_autospec(MistralClient, instance=True)
    client.chat.side_effect = [
        ChatResponse(message=Message(role="assistant", content="ok"))
    ]
    return Agent(client, unittest.mock.MagicMock())


class BadInputTest(unittest.TestCase):
    """Test that /chat endpoint properly handles all forms of bad input."""

    def setUp(self) -> None:
        self.server = make_server(make_agent(), host="127.0.0.1", port=0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)

    def request(self, payload: dict | None = None, raw: bytes | None = None):
        """Make a POST /chat request and return (status, response_body)."""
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

    def test_malformed_json_syntax_error(self) -> None:
        """Malformed JSON with invalid syntax should return 400."""
        status, payload = self.request(raw=b"{oops")
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("invalid JSON", payload.get("error", ""))

    def test_malformed_json_unclosed_object(self) -> None:
        """Malformed JSON with unclosed object should return 400."""
        status, payload = self.request(raw=b'{"message": "hi"')
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("invalid JSON", payload.get("error", ""))

    def test_malformed_json_trailing_comma(self) -> None:
        """Malformed JSON with trailing comma should return 400."""
        status, payload = self.request(raw=b'{"message": "hi",}')
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("invalid JSON", payload.get("error", ""))

    def test_non_object_json_array(self) -> None:
        """Non-object JSON (array) should return 400."""
        status, payload = self.request(raw=b"[1,2,3]")
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("must be an object", payload.get("error", ""))

    def test_non_object_json_string(self) -> None:
        """Non-object JSON (string) should return 400."""
        status, payload = self.request(raw=b'"just a string"')
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("must be an object", payload.get("error", ""))

    def test_non_object_json_number(self) -> None:
        """Non-object JSON (number) should return 400."""
        status, payload = self.request(raw=b'42')
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("must be an object", payload.get("error", ""))

    def test_non_object_json_boolean(self) -> None:
        """Non-object JSON (boolean) should return 400."""
        status, payload = self.request(raw=b'true')
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("must be an object", payload.get("error", ""))

    def test_missing_message_field(self) -> None:
        """Missing 'message' field should return 400."""
        status, payload = self.request({"other_field": "value"})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_null_message_field(self) -> None:
        """Null message field should return 400."""
        status, payload = self.request({"message": None})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_non_string_message_field_number(self) -> None:
        """Non-string message field (number) should return 400."""
        status, payload = self.request({"message": 123})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_non_string_message_field_boolean(self) -> None:
        """Non-string message field (boolean) should return 400."""
        status, payload = self.request({"message": True})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_non_string_message_field_object(self) -> None:
        """Non-string message field (object) should return 400."""
        status, payload = self.request({"message": {"nested": "value"}})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_non_string_message_field_array(self) -> None:
        """Non-string message field (array) should return 400."""
        status, payload = self.request({"message": ["array"]})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_empty_object_body(self) -> None:
        """Empty object body {} should return 400 (missing message)."""
        status, payload = self.request({})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_whitespace_only_message(self) -> None:
        """Whitespace-only message should return 400."""
        status, payload = self.request({"message": "   \n\t  "})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_empty_string_message(self) -> None:
        """Empty string message should return 400."""
        status, payload = self.request({"message": ""})
        self.assertEqual(status, 400, f"Expected 400, got {status}")
        self.assertIn("message", payload.get("error", ""))

    def test_valid_message_still_works(self) -> None:
        """Valid message should still succeed with 200."""
        status, payload = self.request({"message": "hello"})
        self.assertEqual(status, 200, f"Expected 200, got {status}")
        self.assertIn("reply", payload)


if __name__ == "__main__":
    unittest.main()
