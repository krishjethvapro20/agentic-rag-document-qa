import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from agentic_rag.table_loaders import load_table_file, pdf_tables_by_page, rows_to_records  # noqa: E402
import make_table_corpus as corpus  # noqa: E402
from validate_golden import validate  # noqa: E402


def test_rows_keep_the_header_with_every_value():
    out = rows_to_records([["Item", "Qty"], ["desk", "14"], ["chair", "31"]])
    assert out.splitlines() == ["Item: desk | Qty: 14", "Item: chair | Qty: 31"]


def test_blank_and_ragged_rows():
    assert rows_to_records([["A", "B", "C"], [], ["x", "y"], ["", "", ""]]) == "A: x | B: y"


def test_integer_floats_lose_the_decimal_but_real_decimals_stay():
    assert rows_to_records([["Q"], [14.0]]) == "Q: 14"
    assert rows_to_records([["Q"], [4.45]]) == "Q: 4.45"


def test_csv_row_is_one_self_describing_line(tmp_path):
    path = tmp_path / "inv.csv"
    corpus.write_csv(path)
    pages = load_table_file(str(path))
    assert [p for p, _ in pages] == [1]
    assert "Item: Standing desk | Location: Floor 2 | Quantity: 14 | Unit Cost: 320" in pages[0][1]
    assert "Quantity: 22" in pages[0][1]


def test_xlsx_sheet_number_is_the_page_and_names_are_kept(tmp_path):
    path = tmp_path / "budget.xlsx"
    corpus.write_xlsx(path)
    pages = dict(load_table_file(str(path)))
    assert set(pages) == {1, 2}
    assert "(sheet: Q1)" in pages[1] and "Department: Engineering | Budget (thousand USD): 482 | Headcount: 34" in pages[1]
    assert "(sheet: Q2)" in pages[2] and "Department: Marketing | Budget (thousand USD): 240 | Headcount: 13" in pages[2]
    assert "482.0" not in pages[1]


def test_docx_keeps_paragraph_and_table(tmp_path):
    path = tmp_path / "vendors.docx"
    corpus.write_docx(path)
    (page, text), = load_table_file(str(path))
    assert page == 1
    assert "Approved vendors for facilities services" in text
    assert "Vendor: Northgate Security | Service: Security patrol | Contact Person: Idris Varga | Response SLA (hours): 4" in text


def test_pdf_tables_are_extracted_and_can_be_switched_off(tmp_path, monkeypatch):
    path = tmp_path / "rates.pdf"
    corpus.write_shipping_pdf(path)
    monkeypatch.setenv("PDF_TABLES_ENABLED", "true")
    found = pdf_tables_by_page(str(path))
    assert 1 in found
    assert "Region: Europe | Weight class: Heavy | Rate per kg (USD): 4.45 | Transit days: 8" in found[1]
    monkeypatch.setenv("PDF_TABLES_ENABLED", "false")
    assert pdf_tables_by_page(str(path)) == {}


def test_plain_pdfs_without_tables_are_not_changed():
    for name in ("quantum_computing.pdf", "cloud_architecture.pdf", "machine_learning_systems.pdf"):
        assert pdf_tables_by_page(str(ROOT / "eval" / "corpus" / name)) == {}, name


def test_load_document_accepts_tables_and_rejects_other_types(tmp_path):
    from agentic_rag.ingestion import load_document

    csv_path = tmp_path / "inv.csv"
    corpus.write_csv(csv_path)
    docs = load_document(str(csv_path))
    assert docs[0].metadata == {"source": "inv.csv", "page": 1}
    bad = tmp_path / "x.xyz"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Supported formats are .pdf and .txt"):
        load_document(str(bad))
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No extractable text"):
        load_document(str(empty))


class _FakeEmb:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


def test_all_four_formats_index_end_to_end(tmp_path, monkeypatch):
    import agentic_rag.stores as stores_mod
    from agentic_rag.ingestion import index_document

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "store"))
    stores_mod.close_qdrant()
    stores_mod._versioning_ready_dir = None
    stores_mod.init_db()
    try:
        files = {}
        for name, writer in (("inv.csv", corpus.write_csv), ("budget.xlsx", corpus.write_xlsx),
                             ("vendors.docx", corpus.write_docx), ("rates.pdf", corpus.write_shipping_pdf)):
            files[name] = tmp_path / name
            writer(files[name])
        with patch("agentic_rag.ingestion.get_embeddings", return_value=_FakeEmb()):
            results = {name: index_document(str(path)) for name, path in files.items()}
        assert {n: r["status"] for n, r in results.items()} == {n: "success" for n in files}, results
        docs = {d["source"]: d for d in stores_mod.get_indexed_docs()}
        assert set(docs) == set(files)
        assert docs["budget.xlsx"]["max_page"] == 2
    finally:
        stores_mod.close_qdrant()
        stores_mod._versioning_ready_dir = None


def test_table_golden_set_is_grounded_in_the_table_corpus():
    errors, summary = validate(str(ROOT / "eval" / "golden_tables.json"), str(ROOT / "eval" / "corpus_tables"),
                               str(ROOT / "eval" / "corpus_tables_manifest.json"))
    assert errors == [], errors
    assert summary["total"] == 12


def test_table_corpus_and_manifest_match():
    manifest = json.loads((ROOT / "eval" / "corpus_tables_manifest.json").read_text(encoding="utf-8"))
    listed = {m["file"] for m in manifest}
    on_disk = {p.name for p in (ROOT / "eval" / "corpus_tables").iterdir() if p.is_file()}
    assert listed == on_disk
