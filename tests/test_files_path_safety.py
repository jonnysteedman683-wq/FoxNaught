"""Tests for sandboxed file tools with symlinks."""

import os
import tempfile
import unittest

from foxnaught.files import make_read_file, make_write_file


class FileToolsSymlinkTest(unittest.TestCase):
    def setUp(self) -> None:
        # Create a temporary base directory
        self.base = tempfile.mkdtemp()
        # Create a directory outside the base for symlink to point to
        self.outside_dir = tempfile.mkdtemp()
        # Create a file outside that we'll try to access via symlink
        self.outside_file = os.path.join(self.outside_dir, "secret.txt")
        with open(self.outside_file, "w") as f:
            f.write("top secret")

    def tearDown(self) -> None:
        # Clean up temporary directories
        import shutil
        shutil.rmtree(self.base, ignore_errors=True)
        shutil.rmtree(self.outside_dir, ignore_errors=True)

    def test_read_file_rejects_symlink_to_outside_file(self) -> None:
        """Verify read_file rejects symlinks that point outside the working directory."""
        # Create a symlink inside base pointing to outside file
        symlink_path = os.path.join(self.base, "link_to_secret.txt")
        os.symlink(self.outside_file, symlink_path)
        
        read = make_read_file(self.base)
        result = read("link_to_secret.txt")
        
        # Should return an error, not the file content
        self.assertTrue(result.startswith("Error:"), 
                       f"Expected error for symlink to outside file, got: {result}")

    def test_write_file_rejects_symlink_to_outside_file(self) -> None:
        """Verify write_file rejects symlinks that point outside the working directory."""
        # Create a symlink inside base pointing to outside file
        symlink_path = os.path.join(self.base, "link_to_secret.txt")
        os.symlink(self.outside_file, symlink_path)
        
        write = make_write_file(self.base)
        result = write("link_to_secret.txt", "new content")
        
        # Should return an error, not write to the file
        self.assertTrue(result.startswith("Error:"), 
                       f"Expected error for symlink to outside file, got: {result}")

    def test_read_file_rejects_symlink_chain_to_outside(self) -> None:
        """Verify read_file rejects symlink chains that eventually point outside."""
        # Create a directory inside base
        inside_dir = os.path.join(self.base, "inside")
        os.makedirs(inside_dir, exist_ok=True)
        
        # Create a symlink inside pointing to outside file
        symlink_path = os.path.join(inside_dir, "link.txt")
        os.symlink(self.outside_file, symlink_path)
        
        read = make_read_file(self.base)
        result = read("inside/link.txt")
        
        # Should return an error
        self.assertTrue(result.startswith("Error:"), 
                       f"Expected error for symlink chain to outside, got: {result}")

    def test_write_file_rejects_symlink_chain_to_outside(self) -> None:
        """Verify write_file rejects symlink chains that eventually point outside."""
        # Create a directory inside base
        inside_dir = os.path.join(self.base, "inside")
        os.makedirs(inside_dir, exist_ok=True)
        
        # Create a symlink inside pointing to outside file
        symlink_path = os.path.join(inside_dir, "link.txt")
        os.symlink(self.outside_file, symlink_path)
        
        write = make_write_file(self.base)
        result = write("inside/link.txt", "new content")
        
        # Should return an error
        self.assertTrue(result.startswith("Error:"), 
                       f"Expected error for symlink chain to outside, got: {result}")


if __name__ == "__main__":
    unittest.main()
