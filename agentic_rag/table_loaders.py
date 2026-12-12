"""Loaders that turn tables and office files into text sections (no LLM, no network).

Every table row becomes one line "Header: value | Header: value", so a chunk that
contains a row always carries the column names with it. Returns (page, text) pairs;
for XLSX the page is the sheet number.
"""
import csv
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger("agentic_rag.table_loaders")


def _enabled(name: str, default: str = "true") -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes")


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def rows_to_records(rows) -> str:
    clean = [[_cell(c) for c in row] for row in rows]
    clean = [row for row in clean if any(row)]
    if not clean:
        return ""
    if len(clean) == 1:
        return " | ".join(v for v in clean[0] if v)
    header = clean[0]
    lines = []
    for row in clean[1:]:
        pairs = []
        for i, value in enumerate(row):
            if value == "":
                continue
            name = header[i] if i < len(header) and header[i] else f"Column {i + 1}"
            pairs.append(f"{name}: {value}")
        if pairs:
            lines.append(" | ".join(pairs))
    return "\n".join(lines)


def load_csv(path: str) -> List[Tuple[int, str]]:
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    body = rows_to_records(rows)
    return [(1, f"Table: {Path(path).stem}\n{body}")] if body else []


def load_xlsx(path: str) -> List[Tuple[int, str]]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    pages = []
    try:
        for index, sheet in enumerate(workbook.worksheets, start=1):
            body = rows_to_records(list(sheet.iter_rows(values_only=True)))
            if body:
                pages.append((index, f"Table: {Path(path).stem} (sheet: {sheet.title})\n{body}"))
    finally:
        workbook.close()
    return pages


def load_docx(path: str) -> List[Tuple[int, str]]:
    from docx import Document as DocxDocument

    document = DocxDocument(path)
    parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for number, table in enumerate(document.tables, start=1):
        body = rows_to_records([[cell.text for cell in row.cells] for row in table.rows])
        if body:
            parts.append(f"Table {number}:\n{body}")
    text = "\n".join(parts)
    return [(1, text)] if text.strip() else []


def load_table_file(path: str) -> List[Tuple[int, str]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return load_csv(path)
    if suffix == ".xlsx":
        return load_xlsx(path)
    if suffix == ".docx":
        return load_docx(path)
    raise ValueError(f"Not a table file: {suffix}")


def pdf_tables_by_page(path: str) -> Dict[int, str]:
    """Extract ruled tables from a PDF with pdfplumber. Returns {page: text to append}.

    PDF_TABLES_ENABLED=false turns this off (used for the before/after measurement).
    Any failure returns {} so plain-text extraction keeps working.
    """
    if not _enabled("PDF_TABLES_ENABLED"):
        return {}
    try:
        import pdfplumber
    except ImportError:
        return {}
    found: Dict[int, str] = {}
    try:
        with pdfplumber.open(path) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                blocks = []
                for number, rows in enumerate(page.extract_tables(), start=1):
                    body = rows_to_records(rows)
                    if body:
                        blocks.append(f"Table {number}:\n{body}")
                if blocks:
                    found[index] = "\n\n" + "\n\n".join(blocks)
    except Exception as exc:
        logger.warning(f"pdfplumber table extraction failed for {path}: {exc}")
        return {}
    return found
