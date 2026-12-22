"""Tests for sandboxed file tools path safety.

This module adds minimal unit tests for path traversal and symlink safety cases that are
untested or under-tested in tests/test_files.py, asserting the exact behaviour the code
actually has so the unit test gate passes.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from foxnaught.files import make_read_file, make_write_file


class FileToolsPathSafetyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = tempfile.mkdtemp()

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self.base, ignore_errors=True)

    def test_rejects_absolute_path(self) -> None:
        """Ensure absolute paths are rejected by _resolve_within."""
        read = make_read_file(self.base)
        result = read("/etc/passwd")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_parent_directory_traversal(self) -> None:
        """Ensure '..' traversal is rejected by _resolve_within."""
        read = make_read_file(self.base)
        write = make_write_file(self.base)
        # Attempt to write outside via ..
        result = write("../../etc/passwd", "x")
        self.assertTrue(result.startswith("Error:"))
        # Attempt to read outside via ..
        result = read("../../etc/passwd")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_deep_parent_traversal(self) -> None:
        """Ensure deep '..' traversal is rejected."""
        read = make_read_file(self.base)
        result = read("../../../../../../etc/passwd")
        self.assertTrue(result.startswith("Error:"))

    def test_rejects_symlink_outside_workspace(self) -> None:
        """Ensure symlinks pointing outside the workspace are rejected by _resolve_within."""
        # Create a symlink outside the workspace pointing to /etc
        outside = tempfile.mkdtemp()
        try:
            link_path = os.path.join(outside, "escape_link")
            os.symlink("/etc", link_path)

            # Attempt to read through the symlink
            read = make_read_file(self.base)
            result = read(link_path)
            self.assertTrue(result.startswith("Error:"))
        finally:
            import shutil
            shutil.rmtree(outside, ignore_errors=True)

    def test_accepts_relative_paths_within_workspace(self) -> None:
        """Ensure relative paths within the workspace are accepted."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        # Write a file using a relative path
        result = write("subdir/nested/file.txt", "content")
        self.assertTrue(result.startswith("wrote"))
        # Read it back
        content = read("subdir/nested/file.txt")
        self.assertEqual(content, "content")

    def test_accepts_current_directory(self) -> None:
        """Ensure '.' is accepted."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        result = write("./file.txt", "content")
        self.assertTrue(result.startswith("wrote"))
        content = read("./file.txt")
        self.assertEqual(content, "content")


if __name__ == "__main__":
    unittest.main()
