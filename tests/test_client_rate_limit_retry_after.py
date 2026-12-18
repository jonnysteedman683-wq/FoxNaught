"""Focused tests for HTTP 429 rate-limit handling with Retry-After header.

These tests verify that the MistralClient properly handles:
1. HTTP 429 responses with Retry-After header (both seconds and HTTP-date formats)
2. Retry-After header is properly passed to _retry_after_delay()
3. Invalid Retry-After headers fall back to exponential backoff
4. Both chat() and chat_stream() methods handle Retry-After correctly
"""

import json
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from email.message import Message as EmailMessage
from email.utils import format_datetime
from unittest import mock

from foxnaught.client import Message, MistralClient, MistralError


def make_response(body: bytes) -> mock.MagicMock:
    response = mock.MagicMock()
    response.read.return_value = body
    response.__enter__ = mock.MagicMock(return_value=response)
    response.__exit__ = mock.MagicMock(return_value=False)
    return response


class RateLimitRetryAfterTest(unittest.TestCase):
    """Test HTTP 429 rate-limit handling with Retry-After header."""

    def http_error(self, status: int, headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
        """Helper to create HTTPError with headers."""
        hdrs = EmailMessage()
        for key, value in (headers or {}).items():
            hdrs[key] = value
        error = urllib.error.HTTPError("u", status, "error", hdrs, mock.MagicMock())
        error.read = mock.MagicMock(return_value=b'{"code": 1300}')
        return error

    def success_response(self) -> mock.MagicMock:
        """Helper to create successful response."""
        return make_response(
            json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
            ).encode()
        )

    def test_chat_rate_limit_with_retry_after_seconds(self) -> None:
        """Test that chat() respects Retry-After header with seconds value."""
        error = self.http_error(429, {"Retry-After": "10"})
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        self.assertEqual(delay, 10.0, "Should use Retry-After value of 10 seconds")

    def test_chat_rate_limit_with_retry_after_http_date(self) -> None:
        """Test that chat() respects Retry-After header with HTTP-date value."""
        retry_at = datetime.now(timezone.utc) + timedelta(seconds=8)
        error = self.http_error(429, {"Retry-After": format_datetime(retry_at)})
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        self.assertGreaterEqual(delay, 7.0, "Should be close to 8 seconds")
        self.assertLessEqual(delay, 8.0, "Should be close to 8 seconds")

    def test_chat_rate_limit_with_retry_after_capped_at_max(self) -> None:
        """Test that Retry-After values over MAX_RETRY_AFTER_SECONDS are capped."""
        error = self.http_error(429, {"Retry-After": "45"})
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        # MAX_RETRY_AFTER_SECONDS is 30.0
        self.assertEqual(delay, 30.0, "Should cap Retry-After at MAX_RETRY_AFTER_SECONDS")

    def test_chat_rate_limit_with_invalid_retry_after_falls_back_to_backoff(self) -> None:
        """Test that invalid Retry-After header falls back to exponential backoff."""
        error = self.http_error(429, {"Retry-After": "not-a-valid-value"})
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        # Should fall back to first retry delay with jitter
        self.assertGreaterEqual(delay, 0.5)
        self.assertLessEqual(delay, 1.5)

    def test_chat_rate_limit_without_retry_after_uses_backoff(self) -> None:
        """Test that missing Retry-After header uses exponential backoff."""
        error = self.http_error(429, {})
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        # Should use first retry delay with jitter
        self.assertGreaterEqual(delay, 0.5)
        self.assertLessEqual(delay, 1.5)

    def test_chat_stream_rate_limit_with_retry_after_seconds(self) -> None:
        """Test that chat_stream() respects Retry-After header with seconds value."""
        import io
        
        def sse_response(chunks: list[str]) -> io.BytesIO:
            lines = "\n\n".join(f"data: {chunk}" for chunk in chunks) + "\n\ndata: [DONE]\n\n"
            return io.BytesIO(lines.encode())
        
        error = self.http_error(429, {"Retry-After": "12"})
        chunks = [
            json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]})
        ]
        
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, sse_response(chunks)],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            events = list(client.chat_stream([Message(role="user", content="hi")]))
        
        self.assertEqual([e.content for e in events], ["ok"])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        self.assertEqual(delay, 12.0, "chat_stream() should use Retry-After value of 12 seconds")

    def test_chat_stream_rate_limit_with_retry_after_http_date(self) -> None:
        """Test that chat_stream() respects Retry-After header with HTTP-date value."""
        import io
        
        def sse_response(chunks: list[str]) -> io.BytesIO:
            lines = "\n\n".join(f"data: {chunk}" for chunk in chunks) + "\n\ndata: [DONE]\n\n"
            return io.BytesIO(lines.encode())
        
        retry_at = datetime.now(timezone.utc) + timedelta(seconds=6)
        error = self.http_error(429, {"Retry-After": format_datetime(retry_at)})
        chunks = [
            json.dumps({"choices": [{"delta": {"content": "streamed"}, "finish_reason": None}]})
        ]
        
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, sse_response(chunks)],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            events = list(client.chat_stream([Message(role="user", content="hi")]))
        
        self.assertEqual([e.content for e in events], ["streamed"])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        self.assertGreaterEqual(delay, 5.0, "Should be close to 6 seconds")
        self.assertLessEqual(delay, 6.0, "Should be close to 6 seconds")

    def test_chat_rate_limit_with_multiple_retries_and_retry_after(self) -> None:
        """Test multiple retries where each has a Retry-After header."""
        error1 = self.http_error(429, {"Retry-After": "5"})
        error2 = self.http_error(429, {"Retry-After": "10"})
        
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error1, error2, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertEqual(delays, [5.0, 10.0], "Should use Retry-After from each error")

    def test_chat_server_error_503_with_retry_after(self) -> None:
        """Test that server errors (5xx) also respect Retry-After header."""
        error = self.http_error(503, {"Retry-After": "15"})
        with (
            mock.patch(
                "urllib.request.urlopen",
                side_effect=[error, self.success_response()],
            ) as urlopen,
            mock.patch("foxnaught.client.time.sleep") as sleep,
        ):
            client = MistralClient(api_key="test-key")
            result = client.chat([Message(role="user", content="hello")])
        
        self.assertEqual(result.message.content, "ok")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        (delay,) = sleep.call_args.args
        self.assertEqual(delay, 15.0, "Should use Retry-After for 503 errors")


if __name__ == "__main__":
    unittest.main()
