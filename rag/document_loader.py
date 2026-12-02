"""PDF loading with page-preserving metadata."""

from pathlib import Path
from typing import Dict, List


def load_pdf(path: Path) -> List[Dict[str, object]]:
    """Extract non-empty page text and source metadata from one PDF."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires the 'pypdf' package.") from exc

    try:
        reader = PdfReader(str(path))
        pages: List[Dict[str, object]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(
                    {"text": text, "source": path.name, "page": page_number}
                )
        return pages
    except Exception as exc:
        raise RuntimeError(f"Could not extract PDF '{path.name}': {exc}") from exc
