
"""
Automated tests for the GeoPulse GPS validation dashboard.

Tests percentage formatting, validation table construction,
failed validation checks, and optional timestamp reporting.
"""

import pandas as pd
import pytest

from dashboard.components.gps_validation_view import (
    format_percentage,
    build_validation_table,
)


@pytest.fixture
def sample_validation_report():
    """Create a representative GPS validation report."""
    return {
        "total_records": 100,
        "total_columns": 5,
        "missing_values": 2,
        "duplicate_rows": 1,
        "completeness_percentage": 99.6,
        "quality_score": 98.0,
        "coordinates": {
            "Latitude": {
                "status": "Passed",
                "invalid_count": 0,
            },
            "Longitude": {
                "status": "Review Required",
                "invalid_count": 2,
            },
        },
        "measurements": {
            "Distance_KM": {
                "status": "Passed",
                "invalid_count": 0,
            },
            "Speed_KMH": {
                "status": "Review Required",
                "invalid_count": 1,
            },
        },
    }


@pytest.mark.parametrize(
    "value, expected",
    [
        (100, "100.00%"),
        (95.567, "95.57%"),
        (0, "0.00%"),
        (None, "N/A"),
    ],
)
def test_format_percentage(value, expected):
    """Verify percentage formatting for dashboard metrics."""
    assert format_percentage(value) == expected


def test_validation_table_type(sample_validation_report):
    """Ensure the validation table is a pandas DataFrame."""
    result = build_validation_table(sample_validation_report)

    assert isinstance(result, pd.DataFrame)


def test_validation_table_columns(sample_validation_report):
    """Verify that all required display columns exist."""
    result = build_validation_table(sample_validation_report)

    expected_columns = [
        "Category",
        "Validation Check",
        "Invalid Records",
        "Status",
    ]

    assert list(result.columns) == expected_columns


def test_validation_table_row_count(sample_validation_report):
    """Ensure every configured validation check is included."""
    result = build_validation_table(sample_validation_report)

    assert len(result) == 4


def test_validation_categories(sample_validation_report):
    """Verify coordinate and measurement categories."""
    result = build_validation_table(sample_validation_report)

    expected_categories = {
        "Coordinates",
        "Movement Measurements",
    }

    assert set(result["Category"]) == expected_categories


def test_failed_validation_checks(sample_validation_report):
    """Verify that failed checks retain their warning status."""
    result = build_validation_table(sample_validation_report)

    failed = result[
        result["Status"] == "Review Required"
    ]

    assert len(failed) == 2
    assert failed["Invalid Records"].sum() == 3


def test_passed_validation_checks(sample_validation_report):
    """Ensure successful checks contain zero invalid records."""
    result = build_validation_table(sample_validation_report)

    passed = result[result["Status"] == "Passed"]

    assert len(passed) == 2
    assert passed["Invalid Records"].sum() == 0


def test_optional_timestamp_validation(sample_validation_report):
    """Verify optional timestamp validation is displayed."""
    sample_validation_report["timestamps"] = {
        "status": "Review Required",
        "invalid_count": 3,
    }

    result = build_validation_table(sample_validation_report)

    timestamp_rows = result[
        result["Category"] == "Temporal Validation"
    ]

    assert len(result) == 5
    assert len(timestamp_rows) == 1
    assert timestamp_rows.iloc[0]["Validation Check"] == "Timestamp"
    assert timestamp_rows.iloc[0]["Invalid Records"] == 3


def test_unavailable_validation_check(sample_validation_report):
    """Ensure unavailable measurements are represented."""
    sample_validation_report["measurements"]["Speed_KMH"] = {
        "status": "Not Available",
        "invalid_count": None,
    }

    result = build_validation_table(sample_validation_report)

    unavailable = result[
        result["Status"] == "Not Available"
    ]

    assert len(unavailable) == 1
    assert pd.isna(unavailable.iloc[0]["Invalid Records"])
