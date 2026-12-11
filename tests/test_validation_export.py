
"""
GeoPulse - GPS Validation Export Tests

Automated tests for report generation, metadata,
validation summaries, export formats, and error handling.
"""

import io
import json
from datetime import datetime

import pandas as pd
import pytest

from dashboard.components.validation_export import (
    generate_export_metadata,
    summarize_validation_checks,
    determine_validation_status,
    create_export_report,
    export_report_as_json,
    export_report_as_csv,
    export_report_as_text,
    generate_all_export_formats,
)


@pytest.fixture
def valid_gps_data():
    """Create a valid synthetic GPS dataset."""

    return pd.DataFrame(
        {
            "DeviceID": ["D001", "D002", "D003"],
            "Latitude": [23.25, 23.26, 23.27],
            "Longitude": [77.41, 77.42, 77.43],
            "Distance_KM": [1.2, 2.5, 3.1],
            "Speed_KMH": [12.0, 25.0, 31.0],
            "Timestamp": pd.date_range(
                "2026-01-01",
                periods=3,
                freq="h",
            ),
        }
    )


@pytest.fixture
def invalid_gps_data(valid_gps_data):
    """Create GPS observations containing invalid values."""

    dataframe = valid_gps_data.copy()

    dataframe.loc[0, "Latitude"] = 120.0
    dataframe.loc[1, "Longitude"] = 200.0
    dataframe.loc[2, "Speed_KMH"] = -15.0

    return dataframe


@pytest.fixture
def sample_export_report(valid_gps_data):
    """Generate a reusable validation export report."""

    return create_export_report(
        valid_gps_data,
        "Test GPS Dataset",
    )


def test_export_metadata():
    """Verify report metadata contains required information."""

    metadata = generate_export_metadata("Raw GPS")

    assert metadata["project"] == "GeoPulse"
    assert metadata["dataset_name"] == "Raw GPS"
    assert metadata["report_type"] == "GPS Data Quality Validation"
    assert "generated_at" in metadata


def test_metadata_timestamp():
    """Verify the report timestamp is valid and timezone-aware."""

    metadata = generate_export_metadata("Raw GPS")

    timestamp = datetime.fromisoformat(
        metadata["generated_at"]
    )

    assert timestamp.tzinfo is not None


def test_report_structure(sample_export_report):
    """Verify all major report sections are available."""

    expected_keys = {
        "metadata",
        "overall_status",
        "summary",
        "validation",
    }

    assert set(sample_export_report) == expected_keys


def test_valid_dataset_record_count(sample_export_report):
    """Verify the exported report preserves record counts."""

    validation = sample_export_report["validation"]

    assert validation["total_records"] == 3
    assert validation["missing_values"] == 0
    assert validation["duplicate_rows"] == 0


def test_validation_summary(sample_export_report):
    """Verify validation summary counts are consistent."""

    summary = summarize_validation_checks(
        sample_export_report["validation"]
    )

    counted_checks = (
        summary["passed_checks"]
        + summary["failed_checks"]
        + summary["unavailable_checks"]
    )

    assert summary["total_checks"] > 0
    assert summary["total_checks"] == counted_checks
    assert summary["failed_checks"] == 0


def test_invalid_dataset_status(invalid_gps_data):
    """Ensure invalid GPS observations require review."""

    report = create_export_report(
        invalid_gps_data,
        "Invalid GPS Dataset",
    )

    assert report["overall_status"] == "Review Required"
    assert report["summary"]["failed_checks"] >= 1


@pytest.mark.parametrize(
    "missing, duplicates, failed, unavailable, expected",
    [
        (0, 0, 0, 0, "Passed"),
        (1, 0, 0, 0, "Review Required"),
        (0, 1, 0, 0, "Review Required"),
        (0, 0, 1, 0, "Review Required"),
        (0, 0, 0, 1, "Partially Validated"),
    ],
)
def test_overall_validation_status(
    missing,
    duplicates,
    failed,
    unavailable,
    expected,
):
    """Verify overall status for different quality conditions."""

    report = {
        "total_records": 10,
        "missing_values": missing,
        "duplicate_rows": duplicates,
    }

    summary = {
        "total_checks": 4,
        "failed_checks": failed,
        "unavailable_checks": unavailable,
    }

    result = determine_validation_status(
        report,
        summary,
    )

    assert result == expected


def test_json_export(sample_export_report):
    """Verify JSON output can be parsed successfully."""

    json_output = export_report_as_json(
        sample_export_report
    )

    parsed_report = json.loads(json_output)

    assert parsed_report["metadata"]["project"] == "GeoPulse"
    assert parsed_report["validation"]["total_records"] == 3


def test_csv_export(sample_export_report):
    """Verify CSV output contains required validation columns."""

    csv_output = export_report_as_csv(
        sample_export_report
    )

    dataframe = pd.read_csv(
        io.StringIO(csv_output)
    )

    expected_columns = {
        "Dataset",
        "Category",
        "Validation Check",
        "Invalid Records",
        "Status",
        "Overall Status",
    }

    assert expected_columns.issubset(
        dataframe.columns
    )

    assert len(dataframe) > 0

    assert (
        dataframe["Dataset"] == "Test GPS Dataset"
    ).all()


def test_text_export(sample_export_report):
    """Verify readable reports contain important information."""

    text_output = export_report_as_text(
        sample_export_report
    )

    assert "GEOPULSE" in text_output
    assert "Test GPS Dataset" in text_output
    assert "DATASET QUALITY" in text_output
    assert "VALIDATION SUMMARY" in text_output
    assert "LIMITATIONS" in text_output


def test_all_export_formats(valid_gps_data):
    """Verify all supported report formats are generated."""

    reports = generate_all_export_formats(
        valid_gps_data,
        "Complete Export Test",
    )

    assert set(reports) == {
        "csv",
        "json",
        "text",
    }

    for content in reports.values():
        assert isinstance(content, str)
        assert len(content) > 0


def test_empty_dataset_rejected():
    """Ensure empty datasets cannot generate reports."""

    with pytest.raises(ValueError):

        create_export_report(
            pd.DataFrame(),
            "Empty Dataset",
        )


def test_invalid_dataframe_rejected():
    """Ensure unsupported dataset types are rejected."""

    with pytest.raises(TypeError):

        create_export_report(
            [1, 2, 3],
            "Invalid Dataset",
        )


@pytest.mark.parametrize(
    "dataset_name",
    ["", "   ", None],
)
def test_invalid_dataset_name(
    valid_gps_data,
    dataset_name,
):
    """Ensure missing dataset names are rejected."""

    with pytest.raises(ValueError):

        create_export_report(
            valid_gps_data,
            dataset_name,
        )


def test_export_does_not_modify_source(valid_gps_data):
    """Ensure report generation preserves the source dataset."""

    original_data = valid_gps_data.copy(deep=True)

    generate_all_export_formats(
        valid_gps_data,
        "Source Integrity Test",
    )

    pd.testing.assert_frame_equal(
        valid_gps_data,
        original_data,
    )
