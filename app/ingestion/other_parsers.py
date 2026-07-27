"""Parsers for DOCX, TXT, Markdown, CSV. These don't have a page
concept the way PDFs do, so we track section headings instead and
leave page_number as None (documented, not silently wrong)."""
import csv
from docx import Document as DocxDocument


def parse_docx(file_path: str) -> list[dict]:
    """Returns a list of {heading, text} blocks split at heading boundaries."""
    doc = DocxDocument(file_path)
    blocks = []
    current_heading = None
    current_text = []

    def flush():
        if current_text:
            blocks.append({
                "heading": current_heading,
                "text": "\n".join(current_text).strip(),
            })

    for para in doc.paragraphs:
        style = (para.style.name or "").lower()
        if style.startswith("heading") or style == "title":
            flush()
            current_heading = para.text.strip()
            current_text = []
        else:
            if para.text.strip():
                current_text.append(para.text)
    flush()

    # Tables are common in reports; extract them as separate blocks
    for t_idx, table in enumerate(doc.tables):
        rows_text = []
        for row in table.rows:
            rows_text.append(" | ".join(cell.text.strip() for cell in row.cells))
        if rows_text:
            blocks.append({
                "heading": f"Table {t_idx + 1}",
                "text": "\n".join(rows_text),
            })

    return blocks or [{"heading": None, "text": ""}]


def parse_txt_or_md(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_csv(file_path: str) -> str:
    """Flatten CSV rows into readable text so it can be chunked and
    retrieved like any other document. Not a substitute for real
    tabular querying, but fine for Q&A-style lookups."""
    rows = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if header:
                pairs = ", ".join(f"{h}: {v}" for h, v in zip(header, row))
                rows.append(pairs)
            else:
                rows.append(", ".join(row))
    return "\n".join(rows)
