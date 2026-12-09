
"""
GeoPulse - GPS Validation Report Export

Provides reusable functions for exporting GPS data quality
reports in CSV, JSON, and human-readable text formats.
"""

import json
from datetime import datetime, timezone

import pandas as pd

from .gps_validation import generate_validation_report
from .gps_validation_view import build_validation_table


def generate_export_metadata(dataset_name):
    """Generate metadata for an exported validation report."""
    return {
        "project": "GeoPulse",
        "report_type": "GPS Data Quality Validation",
        "dataset_name": dataset_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_type": "Synthetic GPS Observations",
    }


def summarize_validation_checks(report):
    """Summarize passed, failed, and unavailable checks."""
    validation_table = build_validation_table(report)

    status_counts = validation_table["Status"].value_counts()

    return {
        "total_checks": int(len(validation_table)),
        "passed_checks": int(
            status_counts.get("Passed", 0)
        ),
        "failed_checks": int(
            status_counts.get("Review Required", 0)
        ),
        "unavailable_checks": int(
            status_counts.get("Not Available", 0)
        ),
    }


def determine_validation_status(report, summary):
    """Determine the overall dataset validation status."""
    if report["total_records"] == 0:
        return "No Data"

    if (
        summary["failed_checks"] > 0
        or report["missing_values"] > 0
        or report["duplicate_rows"] > 0
    ):
        return "Review Required"

    if (
        summary["unavailable_checks"] > 0
        or summary["total_checks"] == 0
    ):
        return "Partially Validated"

    return "Passed"


def create_export_report(dataframe, dataset_name):
    """Create a structured GPS validation export report."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Cannot export an empty dataset.")

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Dataset name must not be empty.")

    validation_report = generate_validation_report(dataframe)

    summary = summarize_validation_checks(validation_report)

    overall_status = determine_validation_status(
        validation_report,
        summary,
    )

    return {
        "metadata": generate_export_metadata(dataset_name),
        "overall_status": overall_status,
        "summary": summary,
        "validation": validation_report,
    }


def export_report_as_json(export_report):
    """Convert a validation report into formatted JSON."""
    return json.dumps(
        export_report,
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
    )


def export_report_as_csv(export_report):
    """Convert detailed validation checks into CSV format."""
    validation_table = build_validation_table(
        export_report["validation"]
    )

    validation_table.insert(
        0,
        "Dataset",
        export_report["metadata"]["dataset_name"],
    )

    validation_table["Overall Status"] = (
        export_report["overall_status"]
    )

    return validation_table.to_csv(index=False)


def export_report_as_text(export_report):
    """Generate a human-readable validation summary."""
    metadata = export_report["metadata"]
    validation = export_report["validation"]
    summary = export_report["summary"]

    lines = [
        "GEOPULSE - GPS DATA QUALITY REPORT",
        "=" * 50,
        f"Dataset: {metadata['dataset_name']}",
        f"Generated: {metadata['generated_at']}",
        f"Overall Status: {export_report['overall_status']}",
        "",
        "DATASET QUALITY",
        "-" * 50,
        f"Total Records: {validation['total_records']}",
        f"Total Columns: {validation['total_columns']}",
        f"Missing Values: {validation['missing_values']}",
        f"Duplicate Rows: {validation['duplicate_rows']}",
        f"Completeness: {validation['completeness_percentage']}%",
        f"Diagnostic Quality Score: {validation['quality_score']}%",
        "",
        "VALIDATION SUMMARY",
        "-" * 50,
        f"Total Checks: {summary['total_checks']}",
        f"Passed Checks: {summary['passed_checks']}",
        f"Failed Checks: {summary['failed_checks']}",
        f"Unavailable Checks: {summary['unavailable_checks']}",
        "",
        "LIMITATIONS",
        "-" * 50,
        "This report evaluates synthetic GPS data quality.",
        "The diagnostic score does not measure real-world",
        "GPS positional accuracy.",
    ]

    return "\n".join(lines)


def generate_all_export_formats(dataframe, dataset_name):
    """Generate all supported report export formats."""
    report = create_export_report(
        dataframe,
        dataset_name,
    )

    return {
        "json": export_report_as_json(report),
        "csv": export_report_as_csv(report),
        "text": export_report_as_text(report),
    }
