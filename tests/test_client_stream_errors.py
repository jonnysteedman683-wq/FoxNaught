"""Tests for MistralClient.chat_stream error handling.

This module adds minimal unit tests for cases that are either untested or under-tested
in tests/test_client.py, focusing on malformed SSE data chunks and streams that end
without any content.
"""

from __future__ import annotations

import json
import unittest
from unittest import mock

from foxnaught.client import Message, MistralClient, MistralError, StreamEvent


def make_stream_response(lines: list[str]) -> mock.MagicMock:
    """Create a mock response that yields the given SSE lines."""
    response = mock.MagicMock()
    response.__iter__ = mock.MagicMock(side_effect=[iter(lines), StopIteration()])
    return response


class ChatStreamErrorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = MistralClient(api_key="test-key")

    def test_chat_stream_handles_malformed_sse_json_chunk(self) -> None:
        """Ensure that a malformed JSON chunk after 'data:' raises MistralError."""
        lines = [
            b"data: {\n",
            b"data: invalid json here\n",
            b"data: [DONE]\n",
        ]
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value = make_stream_response(lines)
            with self.assertRaises(MistralError) as ctx:
                list(self.client.chat_stream([Message(role="user", content="hi")]))
        self.assertIn("invalid SSE chunk", str(ctx.exception))

    def test_chat_stream_handles_empty_stream(self) -> None:
        """Ensure that an empty stream (no valid chunks) returns an empty iterator."""
        lines: list[bytes] = []
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value = make_stream_response(lines)
            events = list(self.client.chat_stream([Message(role="user", content="hi")]))
        self.assertEqual(events, [])

    def test_chat_stream_handles_stream_with_only_whitespace_lines(self) -> None:
        """Ensure that a stream with only whitespace lines returns an empty iterator."""
        lines = [
            b"\n",
            b"  \n",
            b"\t\n",
        ]
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value = make_stream_response(lines)
            events = list(self.client.chat_stream([Message(role="user", content="hi")]))
        self.assertEqual(events, [])

    def test_chat_stream_handles_stream_with_only_non_data_lines(self) -> None:
        """Ensure that a stream with only non-'data:' lines returns an empty iterator."""
        lines = [
            b"event: message\n",
            b"id: 123\n",
            b"retry: 1000\n",
        ]
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value = make_stream_response(lines)
            events = list(self.client.chat_stream([Message(role="user", content="hi")]))
        self.assertEqual(events, [])

    def test_chat_stream_handles_stream_with_invalid_data_prefix(self) -> None:
        """Ensure that a line starting with 'data' but not 'data:' is ignored."""
        lines = [
            b"dat: {\"choices\": []}\n",
            b"data: {\"choices\": [{\"delta\": {\"content\": \"hi\"}}]}\n",
            b"data: [DONE]\n",
        ]
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value = make_stream_response(lines)
            events = list(self.client.chat_stream([Message(role="user", content="hi")]))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].content, "hi")


if __name__ == "__main__":
    unittest.main()
