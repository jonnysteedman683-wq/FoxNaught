"""Focused tests for list_files path safety."""

import os
import tempfile
import unittest

from foxnaught.files import make_list_files


class ListFilesSafetyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = tempfile.mkdtemp()

    def test_list_files_rejects_parent_directory_escape(self) -> None:
        """Verify list_files rejects '..' path escapes."""
        listing = make_list_files(self.base)
        result = listing("..")
        self.assertTrue(result.startswith("Error:"), f"Expected error for '..', got: {result}")

    def test_list_files_rejects_absolute_path_escape(self) -> None:
        """Verify list_files rejects absolute paths."""
        listing = make_list_files(self.base)
        result = listing("/etc")
        self.assertTrue(result.startswith("Error:"), f"Expected error for '/etc', got: {result}")

    def test_list_files_rejects_absolute_path_root(self) -> None:
        """Verify list_files rejects absolute path to root."""
        listing = make_list_files(self.base)
        result = listing("/")
        self.assertTrue(result.startswith("Error:"), f"Expected error for '/', got: {result}")

    def test_list_files_accepts_valid_relative_paths(self) -> None:
        """Verify list_files works with valid relative paths."""
        listing = make_list_files(self.base)
        # Create a subdirectory
        os.makedirs(os.path.join(self.base, "subdir"), exist_ok=True)
        result = listing("subdir")
        self.assertIn("(empty directory)", result)


if __name__ == "__main__":
    unittest.main()
