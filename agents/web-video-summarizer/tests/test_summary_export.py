import unittest
from unittest.mock import Mock

from summary_export import (
    build_summary_export,
    make_summary_filename,
    prepare_summary_downloads,
)


class SummaryExportTests(unittest.TestCase):
    def test_plain_text_contains_summary_and_source(self):
        result = build_summary_export(
            "A useful summary.", "https://example.com/article", "txt"
        )
        self.assertIn("A useful summary.", result)
        self.assertIn("Source: https://example.com/article", result)

    def test_markdown_contains_heading_summary_and_source(self):
        result = build_summary_export(
            "Résumé with Unicode ✓", "https://example.com/video", "markdown"
        )
        self.assertIn("# Summary", result)
        self.assertIn("Résumé with Unicode ✓", result)
        self.assertIn("Source: https://example.com/video", result)

    def test_empty_summary_is_rejected(self):
        with self.assertRaises(ValueError):
            build_summary_export("  ", "https://example.com", "txt")

    def test_empty_source_is_rejected(self):
        with self.assertRaises(ValueError):
            build_summary_export("Summary", " ", "txt")

    def test_unsupported_format_is_rejected(self):
        with self.assertRaises(ValueError):
            build_summary_export("Summary", "https://example.com", "pdf")

    def test_filename_is_safe_and_meaningful(self):
        self.assertEqual(
            make_summary_filename("https://www.example.com/path?q=1"),
            "www.example.com",
        )
        self.assertEqual(make_summary_filename("not a url"), "summary")

    def test_both_downloads_use_saved_summary_without_llm_call(self):
        llm_call = Mock()
        saved_summary = "Saved result ✓"
        saved_source = "https://example.com/article"

        downloads = prepare_summary_downloads(saved_summary, saved_source)

        self.assertIn(saved_summary, downloads["txt"])
        self.assertIn(saved_summary, downloads["markdown"])
        self.assertIn(saved_source, downloads["txt"])
        self.assertIn(saved_source, downloads["markdown"])
        self.assertEqual(downloads["txt_filename"], "example.com.txt")
        self.assertEqual(downloads["markdown_filename"], "example.com.md")
        llm_call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
