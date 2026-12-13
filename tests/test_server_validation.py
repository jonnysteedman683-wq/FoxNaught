"""Additional validation tests for the HTTP API server.

This module tests edge cases that were not covered in the original test_server.py,
including null message fields, whitespace-only messages, and non-numeric Content-Length.
"""

import json
import threading
import unittest
import urllib.error
import urllib.request

from foxnaught.server import make_server
from tests.test_server import make_agent


class ServerValidationTest(unittest.TestCase):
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
        """Test that missing 'message' field returns 400."""
        status, payload = self.request({"other": "value"})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"].lower())

    def test_null_message_field(self) -> None:
        """Test that null message field returns 400."""
        status, payload = self.request({"message": None})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"].lower())

    def test_non_string_message_field(self) -> None:
        """Test that non-string message field returns 400."""
        status, payload = self.request({"message": 123})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"].lower())

    def test_empty_object_body(self) -> None:
        """Test that empty object body returns 400."""
        status, payload = self.request({})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"].lower())

    def test_whitespace_only_message(self) -> None:
        """Test that whitespace-only message returns 400."""
        status, payload = self.request({"message": "   \n\t  "})
        self.assertEqual(status, 400)
        self.assertIn("message", payload["error"].lower())

    def test_non_numeric_content_length(self) -> None:
        """Test that non-numeric Content-Length header is handled gracefully.
        
        When Content-Length is not a number, int() will raise ValueError,
        which is caught and returns 400.
        """
        import socket
        
        # Connect directly to test raw HTTP handling
        with socket.create_connection(("127.0.0.1", self.server.server_address[1]), timeout=5) as sock:
            # Send request with non-numeric Content-Length
            request = (
                b"POST /chat HTTP/1.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: abc\r\n"
                b"\r\n"
                b'{"message": "hi"}'
            )
            sock.sendall(request)
            sock.settimeout(5)
            
            response = b""
            try:
                while True:
                    chunk = sock.recv(2048)
                    if not chunk:
                        break
                    response += chunk
            except socket.timeout:
                self.fail("Server did not respond to non-numeric Content-Length")
            
            response_str = response.decode()
            self.assertIn("400", response_str)


if __name__ == "__main__":
    unittest.main()
