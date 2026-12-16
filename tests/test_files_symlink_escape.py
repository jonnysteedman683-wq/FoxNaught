"""Test that symlinks inside the working directory pointing outside are rejected."""

from __future__ import annotations

import os
import tempfile
import unittest

from foxnaught.files import make_read_file, make_write_file


class SymlinkEscapeTest(unittest.TestCase):
    def setUp(self) -> None:
        # Create a temporary working directory
        self.base = tempfile.mkdtemp()
        
        # Create a target directory outside the working directory
        self.outside_target = tempfile.mkdtemp(prefix="outside_")
        
        # Create a file in the outside directory
        self.outside_file = os.path.join(self.outside_target, "secret.txt")
        with open(self.outside_file, "w") as f:
            f.write("confidential data")
        
        # Create a symlink inside the working directory pointing to the outside file
        self.symlink_path = os.path.join(self.base, "link_to_secret")
        os.symlink(self.outside_file, self.symlink_path)
        
        # Create tools
        self.write = make_write_file(self.base)
        self.read = make_read_file(self.base)

    def tearDown(self) -> None:
        # Clean up temporary directories
        import shutil
        shutil.rmtree(self.base, ignore_errors=True)
        shutil.rmtree(self.outside_target, ignore_errors=True)

    def test_symlink_to_outside_file_via_read_file(self) -> None:
        """A symlink inside the working directory pointing to an outside file should be rejected by read_file."""
        result = self.read("link_to_secret")
        self.assertTrue(result.startswith("Error:"), 
                       f"Expected error but got: {result}")
        self.assertIn("escapes", result.lower(),
                     f"Expected 'escapes' in error message but got: {result}")

    def test_symlink_to_outside_file_via_write_file(self) -> None:
        """A symlink inside the working directory pointing to an outside file should be rejected by write_file."""
        result = self.write("link_to_secret", "new content")
        self.assertTrue(result.startswith("Error:"),
                       f"Expected error but got: {result}")
        self.assertIn("escapes", result.lower(),
                     f"Expected 'escapes' in error message but got: {result}")

    def test_symlink_to_outside_directory_via_read_file(self) -> None:
        """A symlink inside the working directory pointing to an outside directory should be rejected."""
        # Create a symlink to the outside directory
        outside_dir_link = os.path.join(self.base, "outside_dir")
        os.symlink(self.outside_target, outside_dir_link)
        
        # Try to read a file through the symlink
        result = self.read("outside_dir/secret.txt")
        self.assertTrue(result.startswith("Error:"),
                       f"Expected error but got: {result}")
        self.assertIn("escapes", result.lower(),
                     f"Expected 'escapes' in error message but got: {result}")

    def test_regular_file_inside_working_directory_still_works(self) -> None:
        """Regular files inside the working directory should still be accessible."""
        # Create a regular file inside the working directory
        regular_file = os.path.join(self.base, "regular.txt")
        with open(regular_file, "w") as f:
            f.write("regular content")
        
        # Should be able to read it
        result = self.read("regular.txt")
        self.assertEqual(result, "regular content",
                        f"Expected to read regular file but got: {result}")


if __name__ == "__main__":
    unittest.main()
