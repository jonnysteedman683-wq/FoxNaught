"""Focused edge-case tests for long-term memory handling.

Only standard-library unittest is used. Tests assert the exact behavior the
current code produces.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from foxnaught.longterm import append_longterm, read_longterm


class AppendEmptySummaryNoFileTest(unittest.TestCase):
    """Test appending an empty summary when the file does not exist.

    The current code should not create the file if the summary is empty/whitespace.
    """

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "LONGTERM.md")

    def test_empty_summary_no_file_created(self) -> None:
        # Ensure file does not exist initially
        self.assertFalse(os.path.exists(self.path))
        # Append empty summary
        append_longterm(self.path, 1, "   ")
        # File should still not exist
        self.assertFalse(os.path.exists(self.path))

    def test_none_summary_no_file_created(self) -> None:
        # Ensure file does not exist initially
        self.assertFalse(os.path.exists(self.path))
        # Append None summary
        append_longterm(self.path, 1, None)
        # File should still not exist
        self.assertFalse(os.path.exists(self.path))

    def test_empty_string_summary_no_file_created(self) -> None:
        # Ensure file does not exist initially
        self.assertFalse(os.path.exists(self.path))
        # Append empty string summary
        append_longterm(self.path, 1, "")
        # File should still not exist
        self.assertFalse(os.path.exists(self.path))


class ReadMissingFileReturnsEmptyTest(unittest.TestCase):
    """Test reading a missing file returns empty string."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "MISSING.md")

    def test_read_missing_file_returns_empty(self) -> None:
        self.assertEqual(read_longterm(self.path), "")


if __name__ == "__main__":
    unittest.main()
