"""Focused unit tests for error handling in GitHub tools."""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from unittest import mock

from foxnaught.gh import (
    create_issue,
    list_issues,
    run_gh,
    search_issues,
)


def gh_result(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class RunGhErrorHandlingTest(unittest.TestCase):
    """Test error handling in run_gh() function."""

    def test_empty_stderr_on_nonzero_exit_uses_stdout(self) -> None:
        """If stderr is empty, stdout should be used in error message."""
        with (
            mock.patch.dict("os.environ", {"GH_TOKEN": "t"}),
            mock.patch("shutil.which", return_value="/usr/bin/gh"),
            mock.patch("subprocess.run", return_value=gh_result(stdout="stdout error", returncode=1)),
        ):
            with self.assertRaisesRegex(Exception, "gh failed: stdout error"):
                run_gh(["issue", "list"])

    def test_both_empty_stderr_and_stdout_uses_default_message(self) -> None:
        """If both stderr and stdout are empty, use 'unknown error'."""
        with (
            mock.patch.dict("os.environ", {"GH_TOKEN": "t"}),
            mock.patch("shutil.which", return_value="/usr/bin/gh"),
            mock.patch("subprocess.run", return_value=gh_result(returncode=1)),
        ):
            with self.assertRaisesRegex(Exception, "gh failed: unknown error"):
                run_whitespace = run_gh(["issue", "list"])


class ListIssuesErrorHandlingTest(unittest.TestCase):
    """Test error handling in list_issues() function."""

    def test_missing_required_fields_in_json(self) -> None:
        """If JSON output is missing required fields, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": "Issue 1"}  # Missing 'state' and 'url'
        ])):
            result = list_issues()
            self.assertTrue(result.startswith("Error: gh output has missing required fields"))

    def test_null_values_in_json(self) -> None:
        """If JSON output has null values for required fields, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": None, "title": "Issue 1", "state": "open", "url": "http://example.com"}
        ])):
            result = list_issues()
            self.assertTrue(result.startswith("Error: issue number must be an integer"))

    def test_wrong_type_for_number_field(self) -> None:
        """If 'number' field is a string instead of integer, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": "1", "title": "Issue 1", "state": "open", "url": "http://example.com"}
        ])):
            result = list_issues()
            self.assertTrue(result.startswith("Error: issue number must be an integer"))

    def test_wrong_type_for_title_field(self) -> None:
        """If 'title' field is not a string, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": 123, "state": "open", "url": "http://example.com"}
        ])):
            result = list_issues()
            self.assertTrue(result.startswith("Error: issue title must be a string"))

    def test_wrong_type_for_state_field(self) -> None:
        """If 'state' field is not a string, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": "Issue 1", "state": 1, "url": "http://example.com"}
        ])):
            result = list_issues()
            self.assertTrue(result.startswith("Error: issue state must be a string"))

    def test_wrong_type_for_url_field(self) -> None:
        """If 'url' field is not a string, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": "Issue 1", "state": "open", "url": 123}
        ])):
            result = list_issues()
            self.assertTrue(result.startswith("Error: issue URL must be a string"))

    def test_not_a_list_but_valid_json(self) -> None:
        """If gh output is not a JSON array, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value='{"key": "value"}'):
            result = list_issues()
            self.assertTrue(result.startswith("Error: gh output is not a JSON array"))

    def test_empty_json_array(self) -> None:
        """Empty JSON array should return 'no issues' message."""
        with mock.patch("foxnaught.gh.run_gh", return_value="[]"):
            result = list_issues()
            self.assertEqual(result, "(no open issues)")

    def test_gh_tool_error_surfaces_as_error_string(self) -> None:
        """GHToolError from run_gh should be caught and returned as error string."""
        from foxnaught.gh import GHToolError

        with mock.patch("foxnaught.gh.run_gh", side_effect=GHToolError("authentication failed")):
            result = list_issues()
            self.assertEqual(result, "Error: authentication failed")

    def test_json_decode_error_returns_error_string(self) -> None:
        """JSON decode error should return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value="not valid json at all"):
            result = list_issues()
            self.assertEqual(result, "Error: unexpected gh output")


class SearchIssuesErrorHandlingTest(unittest.TestCase):
    """Test error handling in search_issues() function."""

    def test_missing_required_fields_in_json(self) -> None:
        """If JSON output is missing required fields, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": "Issue 1"}  # Missing 'state' and 'url'
        ])):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: gh output has missing required fields"))

    def test_null_values_in_json(self) -> None:
        """If JSON output has null values for required fields, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": None, "title": "Issue 1", "state": "open", "url": "http://example.com"}
        ])):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: issue number must be an integer"))

    def test_wrong_type_for_number_field(self) -> None:
        """If 'number' field is a string instead of integer, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": "1", "title": "Issue 1", "state": "open", "url": "http://example.com"}
        ])):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: issue number must be an integer"))

    def test_wrong_type_for_title_field(self) -> None:
        """If 'title' field is not a string, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": 123, "state": "open", "url": "http://example.com"}
        ])):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: issue title must be a string"))

    def test_wrong_type_for_state_field(self) -> None:
        """If 'state' field is not a string, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": "Issue 1", "state": 1, "url": "http://example.com"}
        ])):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: issue state must be a string"))

    def test_wrong_type_for_url_field(self) -> None:
        """If 'url' field is not a string, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value=json.dumps([
            {"number": 1, "title": "Issue 1", "state": "open", "url": 123}
        ])):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: issue URL must be a string"))

    def test_not_a_list_but_valid_json(self) -> None:
        """If gh output is not a JSON array, return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value='{"key": "value"}'):
            result = search_issues("test")
            self.assertTrue(result.startswith("Error: gh output is not a JSON array"))

    def test_empty_json_array(self) -> None:
        """Empty JSON array should return 'no matching issues' message."""
        with mock.patch("foxnaught.gh.run_gh", return_value="[]"):
            result = search_issues("test")
            self.assertEqual(result, "(no matching issues)")

    def test_gh_tool_error_surfaces_as_error_string(self) -> None:
        """GHToolError from run_gh should be caught and returned as error string."""
        from foxnaught.gh import GHToolError

        with mock.patch("foxnaught.gh.run_gh", side_effect=GHToolError("authentication failed")):
            result = search_issues("test")
            self.assertEqual(result, "Error: authentication failed")

    def test_json_decode_error_returns_error_string(self) -> None:
        """JSON decode error should return user-friendly error."""
        with mock.patch("foxnaught.gh.run_gh", return_value="not valid json at all"):
            result = search_issues("test")
            self.assertEqual(result, "Error: unexpected gh output")


class CreateIssueErrorHandlingTest(unittest.TestCase):
    """Test error handling in create_issue() function."""

    def test_label_exceeds_100_characters(self) -> None:
        """Labels longer than 100 characters should be rejected."""
        result = create_issue("Title", "Body", labels=["a" * 101])
        self.assertEqual(result, "Error: label exceeds 100 characters")

    def test_multiple_labels_one_too_long(self) -> None:
        """If any label exceeds 100 characters, return error."""
        result = create_issue("Title", "Body", labels=["short", "a" * 101])
        self.assertEqual(result, "Error: label exceeds 100 characters")

    def test_tool_error_returns_error_string(self) -> None:
        """GHToolError from run_gh should be caught and returned as error string."""
        from foxnaught.gh import GHToolError

        with mock.patch("foxnaught.gh.run_gh", side_effect=GHToolError("repository not found")):
            result = create_issue("Title", "Body")
            self.assertEqual(result, "Error: repository not found")

    def test_body_file_cleanup_on_tool_error(self) -> None:
        """Ensure body file is unlinked even when tool error occurs."""
        from foxnaught.gh import GHToolError

        with (
            mock.patch("foxnaught.gh.run_gh", side_effect=GHToolError("denied")),
            mock.patch("os.unlink") as unlink_mock,
        ):
            result = create_issue("Title", "Body")
            self.assertEqual(result, "Error: denied")
            unlink_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
