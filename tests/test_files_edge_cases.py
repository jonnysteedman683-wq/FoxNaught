"""Tests for file tools path edge cases and potential bugs.

These tests verify that foxnaught/files.py correctly handles various
path edge cases including trailing slashes, symlinks, and other
potential issues.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from foxnaught.files import (
    make_list_files,
    make_read_file,
    make_write_file,
)


class FileEdgeCasesTest(unittest.TestCase):
    """Test file tools with various edge cases."""

    def setUp(self) -> None:
        self.base = tempfile.mkdtemp()

    def test_trailing_slash_in_base_dir(self) -> None:
        """Verify that base_dir with trailing slash doesn't cause sandbox errors.
        
        This is a potential bug: if base_dir ends with a separator,
        the check 'resolved.startswith(base + os.sep)' creates a double
        separator which may not match the resolved path.
        """
        base_with_slash = self.base + os.sep
        write = make_write_file(base_with_slash)
        read = make_read_file(base_with_slash)
        
        # Should be able to write and read a file
        result = write("test.txt", "hello world")
        self.assertIn("wrote", result, 
                     f"Failed to write with trailing slash in base_dir: {result}")
        
        content = read("test.txt")
        self.assertEqual(content, "hello world",
                        f"Failed to read with trailing slash in base_dir: {content}")

    def test_symlink_within_workspace(self) -> None:
        """Verify that symlinks within the workspace are handled correctly."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        # Create a file
        write("original.txt", "content")
        
        # Create a symlink to it within the workspace
        link_path = os.path.join(self.base, "link.txt")
        try:
            os.symlink(os.path.join(self.base, "original.txt"), link_path)
            
            # Should be able to read through symlink
            content = read("link.txt")
            self.assertEqual(content, "content",
                            f"Failed to read through symlink: {content}")
        except (OSError, NotImplementedError):
            # Symlinks may not be supported on all platforms
            self.skipTest("Symlinks not supported on this platform")

    def test_symlink_escaping_workspace(self) -> None:
        """Verify that symlinks escaping the workspace are rejected."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        # Create a symlink outside the workspace pointing to a file inside
        outside_file = os.path.join(tempfile.gettempdir(), "outside.txt")
        with open(outside_file, "w") as f:
            f.write("outside content")
        
        link_path = os.path.join(self.base, "escape_link.txt")
        try:
            os.symlink(outside_file, link_path)
            
            # Should not be able to read through escaping symlink
            content = read("escape_link.txt")
            self.assertTrue(content.startswith("Error:"),
                          f"Should reject escaping symlink but got: {content}")
        except (OSError, NotImplementedError):
            # Symlinks may not be supported on all platforms
            self.skipTest("Symlinks not supported on this platform")
        finally:
            # Cleanup
            if os.path.exists(outside_file):
                os.remove(outside_file)

    def test_deeply_nested_path(self) -> None:
        """Verify deeply nested paths are handled correctly."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        # Create deeply nested directory structure
        deep_path = "a/b/c/d/e/f/g.txt"
        result = write(deep_path, "deep content")
        self.assertIn("wrote", result)
        
        content = read(deep_path)
        self.assertEqual(content, "deep content")

    def test_path_with_special_characters(self) -> None:
        """Verify paths with special characters are handled correctly."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        special_names = [
            "file with spaces.txt",
            "file-with-dashes.txt",
            "file_with_underscores.txt",
            "file.multiple.dots.txt",
            "file(parens).txt",
            "file[brackets].txt",
        ]
        
        for filename in special_names:
            result = write(filename, f"content for {filename}")
            self.assertIn("wrote", result, f"Failed to write file with special chars: {filename}")
            
            content = read(filename)
            self.assertEqual(content, f"content for {filename}",
                           f"Failed to read file with special chars: {filename}")

    def test_read_nonexistent_file(self) -> None:
        """Verify reading a non-existent file returns an error."""
        read = make_read_file(self.base)
        content = read("nonexistent.txt")
        self.assertTrue(content.startswith("Error:"),
                      f"Should return error for non-existent file but got: {content}")

    def test_write_to_nonexistent_directory(self) -> None:
        """Verify writing to a non-existent directory creates parent directories."""
        write = make_write_file(self.base)
        
        result = write("new_dir/sub_dir/file.txt", "content")
        self.assertIn("wrote", result)
        
        # Verify the file was created
        read = make_read_file(self.base)
        content = read("new_dir/sub_dir/file.txt")
        self.assertEqual(content, "content")

    def test_empty_file(self) -> None:
        """Verify empty files are handled correctly."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        result = write("empty.txt", "")
        self.assertIn("wrote", result)
        
        content = read("empty.txt")
        self.assertEqual(content, "")

    def test_non_utf8_file_with_replacement(self) -> None:
        """Verify non-UTF-8 files are handled with replacement character."""
        write = make_write_file(self.base)
        
        # Write invalid UTF-8 bytes
        invalid_utf8 = b'\xff\xfe\xfd'
        file_path = os.path.join(self.base, "invalid.txt")
        with open(file_path, "wb") as f:
            f.write(invalid_utf8)
        
        # Should be able to read it (with replacement characters)
        read = make_read_file(self.base)
        content = read("invalid.txt")
        # Content should not crash, but may contain replacement characters
        self.assertIsInstance(content, str)
        # The file should exist and be readable without crashing
        self.assertTrue(os.path.exists(file_path))

    def test_path_with_multiple_consecutive_slashes(self) -> None:
        """Verify paths with multiple consecutive slashes are normalized."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        # Multiple slashes should be normalized by realpath
        result = write("dir//subdir///file.txt", "content")
        self.assertIn("wrote", result)
        
        content = read("dir/subdir/file.txt")  # Read with normalized path
        self.assertEqual(content, "content")

    def test_path_with_parent_directory_references(self) -> None:
        """Verify paths with .. are properly resolved and checked."""
        write = make_write_file(self.base)
        read = make_read_file(self.base)
        
        # A single .. should escape the base directory
        content = read("../other.txt")
        self.assertTrue(content.startswith("Error:"),
                      f"Should reject '..' escape but got: {content}")
        
        # Multiple .. should also escape
        content = read("../../other.txt")
        self.assertTrue(content.startswith("Error:"),
                      f"Should reject '../..' escape but got: {content}")

    def test_absolute_path_from_root(self) -> None:
        """Verify absolute paths are rejected."""
        read = make_read_file(self.base)
        
        # Absolute path should be rejected
        content = read("/etc/passwd")
        self.assertTrue(content.startswith("Error:"),
                      f"Should reject absolute path but got: {content}")

    def test_path_starting_with_separator(self) -> None:
        """Verify paths starting with separator are rejected."""
        read = make_read_file(self.base)
        
        # Path starting with separator (on Unix)
        if os.sep == '/':
            content = read("/subdir/file.txt")
            self.assertTrue(content.startswith("Error:"),
                          f"Should reject path starting with separator but got: {content}")


if __name__ == "__main__":
    unittest.main()
