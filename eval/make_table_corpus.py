"""Writes the invented table corpus into eval/corpus_tables (CSV, XLSX, DOCX, PDF with tables).

Run: python eval/make_table_corpus.py
"""
import csv
import json
from pathlib import Path

CSV_ROWS = [
    ["Item", "Location", "Quantity", "Unit Cost"],
    ["Standing desk", "Floor 2", 14, 320],
    ["Standing desk", "Floor 3", 22, 320],
    ["Ergonomic chair", "Floor 2", 31, 185],
    ["Ergonomic chair", "Floor 3", 27, 185],
    ["Monitor arm", "Floor 2", 46, 60],
    ["Whiteboard", "Floor 3", 9, 140],
    ["Label printer", "Floor 1", 5, 95],
    ["Docking station", "Floor 2", 38, 210],
]
XLSX_SHEETS = {
    "Q1": [["Department", "Budget (thousand USD)", "Headcount"],
           ["Engineering", 482, 34], ["Marketing", 215, 12], ["Support", 168, 19], ["Finance", 97, 6]],
    "Q2": [["Department", "Budget (thousand USD)", "Headcount"],
           ["Engineering", 505, 36], ["Marketing", 240, 13], ["Support", 171, 19], ["Finance", 97, 6]],
}
DOCX_INTRO = "Approved vendors for facilities services. Response times are measured in hours."
DOCX_ROWS = [
    ["Vendor", "Service", "Contact Person", "Response SLA (hours)"],
    ["Brightline Cleaning", "Cleaning", "Maya Okafor", "24"],
    ["Northgate Security", "Security patrol", "Idris Varga", "4"],
    ["Cobalt IT Supplies", "Hardware", "Lena Hoffmann", "48"],
    ["Evergreen Catering", "Catering", "Tomas Reyes", "72"],
]
PDF_INTRO = "Shipping Rate Card. All rates are quoted in USD per kilogram."
PDF_ROWS = [
    ["Region", "Weight class", "Rate per kg (USD)", "Transit days"],
    ["North America", "Light", "4.20", "3"],
    ["North America", "Heavy", "3.10", "5"],
    ["Europe", "Light", "5.80", "6"],
    ["Europe", "Heavy", "4.45", "8"],
    ["Asia Pacific", "Light", "6.90", "9"],
    ["Asia Pacific", "Heavy", "5.35", "12"],
]


def write_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(CSV_ROWS)


def write_xlsx(path):
    from openpyxl import Workbook

    workbook = Workbook()
    first = True
    for name, rows in XLSX_SHEETS.items():
        sheet = workbook.active if first else workbook.create_sheet()
        sheet.title = name
        first = False
        for row in rows:
            sheet.append(row)
    workbook.save(path)


def write_docx(path):
    from docx import Document

    document = Document()
    document.add_paragraph(DOCX_INTRO)
    table = document.add_table(rows=0, cols=4)
    table.style = "Table Grid"
    for row in DOCX_ROWS:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    document.save(path)


def write_shipping_pdf(path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, PDF_INTRO, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    with pdf.table() as table:
        for row in PDF_ROWS:
            cells = table.row()
            for value in row:
                cells.cell(value)
    pdf.output(str(path))


def main():
    out = Path(__file__).resolve().parent / "corpus_tables"
    out.mkdir(exist_ok=True)
    write_csv(out / "office_inventory.csv")
    write_xlsx(out / "quarterly_budget.xlsx")
    write_docx(out / "vendor_contacts.docx")
    write_shipping_pdf(out / "shipping_rates.pdf")
    manifest = [
        {"file": "office_inventory.csv", "doc_family": "office_inventory", "version": None, "kind": "csv", "role": "knowledge"},
        {"file": "quarterly_budget.xlsx", "doc_family": "quarterly_budget", "version": None, "kind": "xlsx", "role": "knowledge"},
        {"file": "vendor_contacts.docx", "doc_family": "vendor_contacts", "version": None, "kind": "docx", "role": "knowledge"},
        {"file": "shipping_rates.pdf", "doc_family": "shipping_rates", "version": None, "kind": "pdf", "role": "knowledge"},
    ]
    (out.parent / "corpus_tables_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("table corpus written:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
