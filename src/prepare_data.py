"""Create the 10-column working dataset from the existing Excel workbook.

The original workbook ``Telco_customer_churn (1).xlsx`` contains three sheets.
``Sheet1`` holds the reduced 10-column dataset (7,043 records).  This script
copies the *values* of that sheet into
``data/Telco_Customer_Churn_Reduced_10_Columns.xlsx`` so the rest of the
project has a clean, predictable file path.  The original workbook is opened
in read-only mode and is never modified.

Usage:
    python -m src.prepare_data
    python -m src.prepare_data --source "path/to/workbook.xlsx" --sheet Sheet1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.config import DATA_PATH, ORIGINAL_DATA_PATH, ORIGINAL_SHEET_NAME, TEN_COLUMNS

HEADER_FILL = PatternFill(start_color="1D4ED8", end_color="1D4ED8", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)
COLUMN_WIDTHS = {
    "CustomerID": 13,
    "Gender": 10,
    "Tenure Months": 15,
    "Contract": 17,
    "Payment Method": 27,
    "Monthly Charges": 16,
    "Total Charges": 14,
    "Churn Label": 12,
    "Churn Value": 12,
    "Churn Reason": 42,
}


def prepare_dataset(
    source_path: Path | str = ORIGINAL_DATA_PATH,
    sheet_name: str = ORIGINAL_SHEET_NAME,
    output_path: Path | str = DATA_PATH,
) -> Path:
    """Copy ``sheet_name`` from ``source_path`` into a new, formatted workbook.

    Values are copied cell-by-cell, including any blank cells, so the working
    dataset contains exactly the same records as the original sheet.
    """
    source_path = Path(source_path)
    output_path = Path(output_path)

    if not source_path.exists():
        raise FileNotFoundError(
            f"Original workbook not found at: {source_path}\n"
            "Place the workbook in the project root or pass --source."
        )
    if Path(source_path).resolve() == output_path.resolve():
        raise ValueError("The output path must be different from the source workbook.")

    source_wb = openpyxl.load_workbook(source_path, read_only=True, data_only=True)
    try:
        if sheet_name not in source_wb.sheetnames:
            raise ValueError(
                f"Sheet '{sheet_name}' was not found. Available sheets: "
                f"{', '.join(source_wb.sheetnames)}"
            )
        source_ws = source_wb[sheet_name]
        rows = [list(row) for row in source_ws.iter_rows(values_only=True)]
    finally:
        source_wb.close()

    if not rows:
        raise ValueError(f"Sheet '{sheet_name}' is empty.")

    header = [str(value).strip() if value is not None else "" for value in rows[0]]
    if header != TEN_COLUMNS:
        raise ValueError(
            "Unexpected columns in the source sheet.\n"
            f"Expected: {TEN_COLUMNS}\nFound:    {header}"
        )

    output_wb = openpyxl.Workbook()
    output_ws = output_wb.active
    output_ws.title = "Telco_Churn"

    for row_index, row in enumerate(rows, start=1):
        for column_index, value in enumerate(row, start=1):
            cell = output_ws.cell(row=row_index, column=column_index, value=value)
            if row_index == 1:
                cell.font = HEADER_FONT
                cell.fill = HEADER_FILL
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif column_index in (6, 7):          # Monthly Charges, Total Charges
                cell.number_format = "#,##0.00"
            elif column_index == 9:               # Churn Value
                cell.number_format = "0"

    last_column = get_column_letter(len(TEN_COLUMNS))
    last_row = len(rows)
    output_ws.freeze_panes = "A2"
    output_ws.auto_filter.ref = f"A1:{last_column}{last_row}"
    output_ws.row_dimensions[1].height = 22
    for index, column_name in enumerate(TEN_COLUMNS, start=1):
        output_ws.column_dimensions[get_column_letter(index)].width = COLUMN_WIDTHS[column_name]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_wb.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the 10-column working dataset from the existing Excel workbook."
    )
    parser.add_argument("--source", default=str(ORIGINAL_DATA_PATH), help="Path to the original workbook")
    parser.add_argument("--sheet", default=ORIGINAL_SHEET_NAME, help="Source sheet name (default: Sheet1)")
    parser.add_argument("--output", default=str(DATA_PATH), help="Destination .xlsx path")
    args = parser.parse_args()

    output = prepare_dataset(args.source, args.sheet, args.output)

    check_wb = openpyxl.load_workbook(output, read_only=True)
    try:
        ws = check_wb[check_wb.sheetnames[0]]
        print(f"Working dataset created: {output}")
        print(f"Sheet: {ws.title} | records: {ws.max_row - 1:,} | columns: {ws.max_column}")
    finally:
        check_wb.close()


if __name__ == "__main__":
    main()
