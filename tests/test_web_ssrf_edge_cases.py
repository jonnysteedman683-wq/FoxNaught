"""Focused SSRF edge-case tests for fetch_url.

These tests verify that fetch_url rejects non-http(s) schemes and private/loopback/link-local
addresses, including IPv6 variants. Tests use mocks and make no real network calls.
"""

from __future__ import annotations

import unittest
from unittest import mock

from foxnaught.web import fetch_url


class SSRFSchemeRejectionTest(unittest.TestCase):
    """Verify non-http(s) schemes are rejected."""

    def test_rejects_file_scheme(self) -> None:
        result = fetch_url("file:///etc/passwd")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_ftp_scheme(self) -> None:
        result = fetch_url("ftp://example.com/file")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_gopher_scheme(self) -> None:
        result = fetch_url("gopher://example.com/1")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_data_scheme(self) -> None:
        result = fetch_url("data:text/plain;base64,SGVsbG8=")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_mailto_scheme(self) -> None:
        result = fetch_url("mailto:test@example.com")
        self.assertTrue(result.startswith("Error:"))


class SSRFIPv6LoopbackTest(unittest.TestCase):
    """Verify IPv6 loopback address (::1) is rejected."""

    def test_rejects_ipv6_loopback(self) -> None:
        # ::1 resolves to loopback
        loopback_addrinfo = [
            (2, 1, 6, "", ("::1", 0, 0, 0))
        ]
        with mock.patch("socket.getaddrinfo", return_value=loopback_addrinfo):
            result = fetch_url("http://example.com/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))


class SSRFIPv6LinkLocalTest(unittest.TestCase):
    """Verify IPv6 link-local addresses (fe80::/10) are rejected."""

    def test_rejects_ipv6_link_local(self) -> None:
        # fe80::1 is a link-local address
        linklocal_addrinfo = [
            (2, 1, 6, "", ("fe80::1", 0, 0, 0))
        ]
        with mock.patch("socket.getaddrinfo", return_value=linklocal_addrinfo):
            result = fetch_url("http://example.com/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))


class SSRFIPv6UnspecifiedTest(unittest.TestCase):
    """Verify IPv6 unspecified address (::) is rejected."""

    def test_rejects_ipv6_unspecified(self) -> None:
        # :: is the unspecified address
        unspecified_addrinfo = [
            (2, 1, 6, "", ("::", 0, 0, 0))
        ]
        with mock.patch("socket.getaddrinfo", return_value=unspecified_addrinfo):
            result = fetch_url("http://example.com/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))


class SSRFIPv4MappedIPv6Test(unittest.TestCase):
    """Verify IPv4-mapped IPv6 addresses are rejected if they represent private/loopback."""

    def test_rejects_ipv4_mapped_loopback(self) -> None:
        # ::ffff:127.0.0.1 is IPv4 loopback mapped to IPv6
        mapped_loopback_addrinfo = [
            (2, 1, 6, "", ("::ffff:127.0.0.1", 0, 0, 0))
        ]
        with mock.patch("socket.getaddrinfo", return_value=mapped_loopback_addrinfo):
            result = fetch_url("http://example.com/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))

    def test_rejects_ipv4_mapped_private(self) -> None:
        # ::ffff:10.0.0.1 is private IPv4 mapped to IPv6
        mapped_private_addrinfo = [
            (2, 1, 6, "", ("::ffff:10.0.0.1", 0, 0, 0))
        ]
        with mock.patch("socket.getaddrinfo", return_value=mapped_private_addrinfo):
            result = fetch_url("http://example.com/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))


class SSRFRedirectToIPv6LoopbackTest(unittest.TestCase):
    """Verify redirects to IPv6 loopback addresses are rejected."""

    def test_rejects_redirect_to_ipv6_loopback(self) -> None:
        loopback_addrinfo = [
            (2, 1, 6, "", ("::1", 0, 0, 0))
        ]
        redirecting = mock.MagicMock()
        redirecting.status = 302
        redirecting.reason = "Found"
        redirecting.headers = {"Location": "http://[::1]/secret"}
        redirecting.read.return_value = b""

        with (
            mock.patch(
                "socket.getaddrinfo",
                side_effect=[loopback_addrinfo, loopback_addrinfo],
            ),
            mock.patch(
                "foxnaught.web._open_pinned",
                return_value=mock.MagicMock(getresponse=mock.MagicMock(return_value=redirecting)),
            ),
        ):
            result = fetch_url("http://example.com/redirect")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))


class SSRFHostnameVariationsTest(unittest.TestCase):
    """Verify various hostname formats that resolve to unsafe addresses are rejected."""

    def test_rejects_localhost_variations(self) -> None:
        # localhost resolves to loopback
        localhost_addrinfo = [
            (2, 1, 6, "", ("127.0.0.1", 0)),
            (2, 1, 6, "", ("::1", 0, 0, 0)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=localhost_addrinfo):
            result = fetch_url("http://localhost/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))

    def test_rejects_ipv4_loopback_numeric(self) -> None:
        loopback_addrinfo = [
            (2, 1, 6, "", ("127.0.0.1", 0)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=loopback_addrinfo):
            result = fetch_url("http://127.0.0.1/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))

    def test_rejects_ipv6_loopback_numeric(self) -> None:
        loopback_addrinfo = [
            (2, 1, 6, "", ("::1", 0, 0, 0)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=loopback_addrinfo):
            result = fetch_url("http://[::1]/")
        self.assertTrue(result.startswith("Error: refusing to fetch non-public"))


if __name__ == "__main__":
    unittest.main()
