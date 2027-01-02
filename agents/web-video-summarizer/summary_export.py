"""Helpers for exporting a generated summary without another model call."""

import re
from urllib.parse import urlparse


def build_summary_export(summary: str, source_url: str, file_format: str) -> str:
    """Return a UTF-8 text or Markdown export containing the source URL."""
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Summary must not be empty.")
    if not isinstance(source_url, str) or not source_url.strip():
        raise ValueError("Source URL must not be empty.")

    clean_summary = summary.strip()
    clean_source = source_url.strip()
    if file_format == "txt":
        return f"Summary\n=======\n\n{clean_summary}\n\nSource: {clean_source}\n"
    if file_format == "markdown":
        return f"# Summary\n\n{clean_summary}\n\n---\n\nSource: {clean_source}\n"
    raise ValueError("file_format must be 'txt' or 'markdown'.")


def make_summary_filename(source_url: str) -> str:
    """Create a safe, readable filename from a URL hostname."""
    if not isinstance(source_url, str) or not source_url.strip():
        return "summary"
    hostname = urlparse(source_url.strip()).hostname or "summary"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", hostname).strip("._-").lower()
    return (stem or "summary")[:80]


def prepare_summary_downloads(summary: str, source_url: str) -> dict[str, str]:
    """Prepare both exports exclusively from saved values; never invokes an LLM."""
    filename = make_summary_filename(source_url)
    return {
        "txt": build_summary_export(summary, source_url, "txt"),
        "markdown": build_summary_export(summary, source_url, "markdown"),
        "txt_filename": f"{filename}.txt",
        "markdown_filename": f"{filename}.md",
    }
