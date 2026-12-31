"""HouseWise modular reporting & document generation engine."""

from src.reporting.csv_report import generate_csv_report
from src.reporting.data_prep import (
    ReportContext,
    ReportValidationError,
    build_report_dataframe_from_batch,
    build_report_dataframe_from_single,
    validate_and_normalize_report_data,
)
from src.reporting.excel_report import generate_excel_report
from src.reporting.pdf_report import generate_pdf_report

__all__ = [
    "ReportContext",
    "ReportValidationError",
    "build_report_dataframe_from_batch",
    "build_report_dataframe_from_single",
    "validate_and_normalize_report_data",
    "generate_csv_report",
    "generate_excel_report",
    "generate_pdf_report",
]
