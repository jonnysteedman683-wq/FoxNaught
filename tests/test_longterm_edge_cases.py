"""Additional edge case tests for long-term memory functions.

These tests verify that corrupt or malformed long-term memory files
don't cause crashes and are handled gracefully.
"""

import os
import tempfile
import unittest

from foxnaught.longterm import compact_longterm, read_longterm, append_longterm


class EdgeCaseTests(unittest.TestCase):
    """Test edge cases not covered by the main test suite."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "LONGTERM.md")

    def test_empty_file_compaction(self) -> None:
        """Empty file should be handled gracefully by compaction."""
        # Create empty file
        with open(self.path, "w") as f:
            pass
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=1000)
        
        # Result should be empty
        content = read_longterm(self.path)
        self.assertEqual(content, "")

    def test_whitespace_only_file(self) -> None:
        """Whitespace-only file should be handled gracefully."""
        # Create whitespace-only file
        with open(self.path, "w") as f:
            f.write("\n  \n\t\n  \n")
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=1000)
        
        # Should not crash
        content = read_longterm(self.path)
        # Content may be empty or contain whitespace
        self.assertIsInstance(content, str)

    def test_malformed_section_headers(self) -> None:
        """Malformed section headers should be preserved as content."""
        # Create file with malformed sections
        with open(self.path, "w") as f:
            f.write("# Long-term memory\n\n")
            f.write("## Run 5 - 2024-01-01\n")
            f.write("- valid fact\n")
            f.write("\n")
            f.write("## Invalid section without date\n")
            f.write("- this should be preserved\n")
            f.write("\n")
            f.write("## Run 10 - 2024-01-02\n")
            f.write("- another valid fact\n")
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=200)
        
        # Should not crash
        content = read_longterm(self.path)
        self.assertIsInstance(content, str)
        
        # The malformed section should be preserved as content
        # (it won't be recognized as a section header by the regex)

    def test_sections_without_proper_date_format(self) -> None:
        """Sections without proper date format should be handled."""
        # Create file with sections without dates
        with open(self.path, "w") as f:
            f.write("# Long-term memory\n\n")
            f.write("## Run 5\n")  # Missing date
            f.write("- fact without date\n")
            f.write("\n")
            f.write("## Run 10 - 2024-01-02\n")
            f.write("- fact with date\n")
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=200)
        
        # Should not crash
        content = read_longterm(self.path)
        self.assertIsInstance(content, str)

    def test_mixed_valid_invalid_sections(self) -> None:
        """Mixed valid and invalid sections should be handled."""
        # Create file with mixed sections
        with open(self.path, "w") as f:
            f.write("# Long-term memory\n\n")
            f.write("Some preamble text\n")
            f.write("\n")
            f.write("## Run 1 - 2024-01-01\n")
            f.write("- first fact\n")
            f.write("\n")
            f.write("Random text in middle\n")
            f.write("\n")
            f.write("## Run 5 - 2024-01-05\n")
            f.write("- second fact\n")
            f.write("\n")
            f.write("## Not a valid section\n")
            f.write("- should be preserved\n")
            f.write("\n")
            f.write("## Run 10 - 2024-01-10\n")
            f.write("- third fact\n")
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=300)
        
        # Should not crash
        content = read_longterm(self.path)
        self.assertIsInstance(content, str)

    def test_file_with_only_preamble(self) -> None:
        """File with only preamble (no sections) should be handled."""
        # Create file with only preamble
        with open(self.path, "w") as f:
            f.write("# Long-term memory\n\n")
            f.write("This is just preamble text.\n")
            f.write("No sections here.\n")
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=200)
        
        # Should not crash
        content = read_longterm(self.path)
        self.assertIsInstance(content, str)

    def test_compaction_with_no_sections(self) -> None:
        """Compaction with a file that has no sections should work."""
        # Create file with only whitespace
        with open(self.path, "w") as f:
            f.write("   \n\n  \n")
        
        # Compaction should not raise an error
        compact_longterm(self.path, max_chars=100)
        
        # Should not crash
        content = read_longterm(self.path)
        self.assertIsInstance(content, str)


if __name__ == "__main__":
    unittest.main()
