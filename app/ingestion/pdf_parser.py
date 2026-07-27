"""
PDF parsing with layout awareness (headings via font-size heuristics)
and OCR fallback for scanned pages.

Design note: OCR quality varies a lot (PRD Section 9 flags this
explicitly). We tag every OCR'd page so downstream code / the UI can
show "low confidence, OCR-derived" instead of pretending it's as
reliable as extracted text.
"""
import fitz  # PyMuPDF
from dataclasses import dataclass
from ..config import settings


@dataclass
class PageContent:
    page_number: int
    text: str
    headings: list[str]
    ocr_used: bool


def _looks_like_heading(span: dict, body_font_size: float) -> bool:
    # Heuristic: bold or noticeably larger than the page's modal font size
    size = span.get("size", 0)
    flags = span.get("flags", 0)
    is_bold = bool(flags & 2 ** 4)
    return size > body_font_size * 1.15 or is_bold


def _extract_page_with_layout(page) -> tuple[str, list[str]]:
    d = page.get_text("dict")
    font_sizes = []
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                font_sizes.append(span.get("size", 0))
    body_font_size = max(set(font_sizes), key=font_sizes.count) if font_sizes else 10.0

    text_parts, headings = [], []
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            line_text = "".join(s.get("text", "") for s in line.get("spans", []))
            if not line_text.strip():
                continue
            if line.get("spans") and _looks_like_heading(line["spans"][0], body_font_size):
                headings.append(line_text.strip())
                text_parts.append(f"\n## {line_text.strip()}\n")
            else:
                text_parts.append(line_text)
    return "\n".join(text_parts), headings


def _ocr_page(page) -> str:
    """Rasterize the page and OCR it. Only called when a page has no
    extractable text layer (i.e. it's a scanned image)."""
    import pytesseract
    from PIL import Image
    import io

    pix = page.get_pixmap(dpi=300)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img, lang=settings.ocr_lang)


def parse_pdf(file_path: str) -> list[PageContent]:
    doc = fitz.open(file_path)
    pages = []
    for i, page in enumerate(doc):
        text, headings = _extract_page_with_layout(page)
        ocr_used = False

        if len(text.strip()) < 20 and settings.ocr_enabled:
            # No meaningful text layer -> likely a scanned page
            try:
                text = _ocr_page(page)
                ocr_used = True
            except Exception as e:
                text = ""
                print(f"[WARN] OCR failed on page {i+1} of {file_path}: {e}")

        pages.append(PageContent(
            page_number=i + 1,
            text=text,
            headings=headings,
            ocr_used=ocr_used,
        ))
    doc.close()
    return pages
