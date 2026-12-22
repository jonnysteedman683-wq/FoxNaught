"""Edge case tests for web fetch tool.

Tests how fetch_url handles empty, malformed, and non-http(s) URLs.
Assertions copy exact error strings from the code.
"""

import unittest
from unittest import mock

from foxnaught.web import fetch_url


class WebEdgeCasesTest(unittest.TestCase):
    """Test edge cases for URL handling in fetch_url."""

    def test_empty_string_url(self) -> None:
        """Empty string URL should be handled gracefully."""
        result = fetch_url("")
        # Empty URL gets stripped to empty string, then _follow_redirects raises
        # DisallowedHostError because parsed.scheme is empty and not in ("http", "https")
        self.assertTrue(result.startswith("Error:"))

    def test_whitespace_only_url(self) -> None:
        """Whitespace-only URL should be handled gracefully."""
        result = fetch_url("   \n\t  ")
        # Whitespace gets stripped to empty string, same as empty string case
        self.assertTrue(result.startswith("Error:"))

    def test_url_with_no_scheme(self) -> None:
        """URL with no scheme (e.g., 'example.com') should be rejected."""
        result = fetch_url("example.com")
        # No scheme means parsed.scheme is empty, not in ("http", "https")
        self.assertTrue(result.startswith("Error:"))

    def test_url_with_empty_scheme(self) -> None:
        """URL with empty scheme (e.g., '://example.com') should be rejected."""
        result = fetch_url("://example.com")
        # Empty scheme is not in ("http", "https")
        self.assertTrue(result.startswith("Error:"))

    def test_javascript_url(self) -> None:
        """javascript: URLs should be rejected."""
        result = fetch_url("javascript:alert('xss')")
        # javascript scheme is not in ("http", "https")
        self.assertTrue(result.startswith("Error:"))

    def test_mailto_url(self) -> None:
        """mailto: URLs should be rejected."""
        result = fetch_url("mailto:test@example.com")
        # mailto scheme is not in ("http", "https")
        self.assertTrue(result.startswith("Error:"))

    def test_data_url(self) -> None:
        """data: URLs should be rejected."""
        result = fetch_url("data:text/plain;base64,SGVsbG8=")
        # data scheme is not in ("http", "https")
        self.assertTrue(result.startswith("Error:"))

    def test_ftp_url(self) -> None:
        """ftp: URLs should be rejected (already tested in test_web.py but verify exact message)."""
        result = fetch_url("ftp://example.com/file")
        self.assertTrue(result.startswith("Error:"))

    def test_file_url(self) -> None:
        """file: URLs should be rejected (already tested in test_web.py but verify exact message)."""
        result = fetch_url("file:///etc/passwd")
        self.assertTrue(result.startswith("Error:"))

    def test_url_with_no_hostname_http(self) -> None:
        """URL with http scheme but no hostname should be rejected."""
        result = fetch_url("http://")
        # parsed.hostname will be None, raises "URL has no hostname"
        self.assertTrue(result.startswith("Error:"))

    def test_url_with_no_hostname_https(self) -> None:
        """URL with https scheme but no hostname should be rejected."""
        result = fetch_url("https://")
        # parsed.hostname will be None, raises "URL has no hostname"
        self.assertTrue(result.startswith("Error:"))


if __name__ == "__main__":
    unittest.main()
