
"""
GeoPulse - Retail Mobility Analytics Tests

Tests geographical zone assignment, GPS data preparation,
activity scoring, zone classification, ranking,
summary generation, and input validation.
"""

import numpy as np
import pandas as pd
import pytest

from geopulse.analytics.retail_mobility import (
    prepare_retail_data,
    assign_geographical_zones,
    calculate_zone_activity,
    calculate_activity_score,
    classify_activity_zones,
    rank_activity_zones,
    analyze_retail_mobility,
    get_high_activity_zones,
    generate_retail_summary,
)

@pytest.fixture
def sample_gps_data():
    """Create synthetic observations across three zones."""

    return pd.DataFrame(
        {
            "DeviceID": [
                "D001",
                "D002",
                "D003",
                "D004",
                "D005",
            ],
            "Latitude": [
                23.251,
                23.252,
                23.253,
                23.281,
                23.291,
            ],
            "Longitude": [
                77.411,
                77.412,
                77.413,
                77.441,
                77.451,
            ],
            "Timestamp": pd.date_range(
                "2026-01-01",
                periods=5,
                freq="h",
            ),
        }
    )

@pytest.fixture
def zone_summary(sample_gps_data):
    """Generate a complete retail mobility analysis."""

    return analyze_retail_mobility(
        sample_gps_data,
        grid_size=0.01,
    )

def test_prepare_valid_data(sample_gps_data):
    """Ensure valid GPS observations are preserved."""

    result = prepare_retail_data(sample_gps_data)

    assert len(result) == 5
    assert result["DeviceID"].nunique() == 5

def test_invalid_coordinates_removed(sample_gps_data):
    """Ensure invalid geographical coordinates are removed."""

    data = sample_gps_data.copy()

    data.loc[0, "Latitude"] = 120
    data.loc[1, "Longitude"] = 200

    result = prepare_retail_data(data)

    assert len(result) == 3
    assert result["Latitude"].between(-90, 90).all()
    assert result["Longitude"].between(-180, 180).all()

def test_invalid_device_ids_removed(sample_gps_data):
    """Ensure missing and blank device IDs are removed."""

    data = sample_gps_data.copy()

    data.loc[0, "DeviceID"] = None
    data.loc[1, "DeviceID"] = "   "

    result = prepare_retail_data(data)

    assert len(result) == 3

def test_duplicate_observations_removed(sample_gps_data):
    """Ensure duplicate GPS observations are removed."""

    data = pd.concat(
        [sample_gps_data, sample_gps_data],
        ignore_index=True,
    )

    result = prepare_retail_data(data)

    assert len(result) == 5
    assert result.duplicated().sum() == 0

def test_missing_columns_rejected(sample_gps_data):
    """Ensure required geographical columns are validated."""

    data = sample_gps_data.drop(columns=["Latitude"])

    with pytest.raises(ValueError):
        prepare_retail_data(data)

def test_invalid_input_type():
    """Ensure unsupported input types are rejected."""

    with pytest.raises(TypeError):
        prepare_retail_data([1, 2, 3])

def test_empty_dataset_rejected(sample_gps_data):
    """Ensure empty GPS datasets are rejected."""

    with pytest.raises(ValueError):
        prepare_retail_data(sample_gps_data.iloc[:0])

def test_geographical_zone_assignment(sample_gps_data):
    """Verify observations are assigned to correct grid cells."""

    result = assign_geographical_zones(
        sample_gps_data,
        grid_size=0.01,
    )

    assert "Zone_ID" in result.columns
    assert "Latitude_Zone" in result.columns
    assert "Longitude_Zone" in result.columns

    assert result["Zone_ID"].nunique() == 3

    assert result.iloc[0]["Zone_ID"] == "2325_7741"

@pytest.mark.parametrize(
    "grid_size",
    [0, -0.01, 2, np.nan, np.inf],
)
def test_invalid_grid_size(sample_gps_data, grid_size):
    """Ensure unsupported grid sizes are rejected."""

    with pytest.raises(ValueError):
        assign_geographical_zones(
            sample_gps_data,
            grid_size=grid_size,
        )

def test_zone_activity_counts(sample_gps_data):
    """Verify observation counts across geographical zones."""

    result = calculate_zone_activity(sample_gps_data)

    assert len(result) == 3
    assert result["Total_Observations"].sum() == 5
    assert result["Unique_Devices"].max() == 3

def test_activity_share_percentage(sample_gps_data):
    """Verify activity shares account for all observations."""

    result = calculate_zone_activity(sample_gps_data)

    assert result[
        "Activity_Share_Percentage"
    ].sum() == pytest.approx(100)

def test_unique_device_count(sample_gps_data):
    """Ensure repeated observations do not inflate device counts."""

    data = sample_gps_data.copy()

    data.loc[1, "DeviceID"] = "D001"

    result = calculate_zone_activity(data)

    busiest_zone = result.sort_values(
        "Total_Observations",
        ascending=False,
    ).iloc[0]

    assert busiest_zone["Total_Observations"] == 3
    assert busiest_zone["Unique_Devices"] == 2
    assert busiest_zone["Observations_Per_Device"] == 1.5

def test_activity_score_range(zone_summary):
    """Ensure activity scores remain within valid bounds."""

    assert zone_summary[
        "Activity_Score"
    ].between(0, 100).all()

def test_activity_score_weighting():
    """Verify observation and device weighting calculations."""

    data = pd.DataFrame(
        {
            "Total_Observations": [10, 5],
            "Unique_Devices": [5, 5],
        }
    )

    result = calculate_activity_score(data)

    assert result.iloc[0]["Activity_Score"] == 100
    assert result.iloc[1]["Activity_Score"] == 80

def test_activity_classification():
    """Verify activity category boundaries."""

    data = pd.DataFrame(
        {
            "Activity_Score": [
                100,
                75,
                74.99,
                40,
                39.99,
                0,
            ]
        }
    )

    result = classify_activity_zones(data)

    expected = [
        "High Activity",
        "High Activity",
        "Moderate Activity",
        "Moderate Activity",
        "Low Activity",
        "Low Activity",
    ]

    assert result["Activity_Category"].tolist() == expected

def test_zone_ranking(zone_summary):
    """Ensure activity zones are ranked correctly."""

    assert zone_summary["Zone_Rank"].tolist() == [1, 2, 3]

    assert zone_summary[
        "Activity_Score"
    ].is_monotonic_decreasing

    assert zone_summary.iloc[0]["Activity_Score"] == 100

def test_deterministic_ranking():
    """Ensure tied activity scores have consistent rankings."""

    data = pd.DataFrame(
        {
            "Zone_ID": ["B", "A"],
            "Activity_Score": [50, 50],
            "Unique_Devices": [2, 2],
            "Total_Observations": [3, 3],
        }
    )

    result = rank_activity_zones(data)

    assert result["Zone_ID"].tolist() == ["A", "B"]

def test_high_activity_zones(zone_summary):
    """Ensure only high-activity zones are returned."""

    result = get_high_activity_zones(
        zone_summary,
        top_n=5,
    )

    assert len(result) == 1

    assert (
        result["Activity_Category"] == "High Activity"
    ).all()

@pytest.mark.parametrize("top_n", [0, -1, 1.5])
def test_invalid_top_n(zone_summary, top_n):
    """Ensure invalid ranking limits are rejected."""

    with pytest.raises(ValueError):
        get_high_activity_zones(
            zone_summary,
            top_n=top_n,
        )

def test_retail_summary(zone_summary):
    """Verify overall retail mobility statistics."""

    summary = generate_retail_summary(zone_summary)

    assert summary["total_zones"] == 3
    assert summary["total_observations"] == 5
    assert summary["high_activity_zones"] == 1
    assert summary["moderate_activity_zones"] == 0
    assert summary["low_activity_zones"] == 2
    assert summary["highest_activity_score"] == 100
    assert "limitations" in summary

def test_complete_analysis_columns(zone_summary):
    """Verify the complete analysis output structure."""

    expected_columns = {
        "Zone_Rank",
        "Zone_ID",
        "Center_Latitude",
        "Center_Longitude",
        "Total_Observations",
        "Unique_Devices",
        "Observations_Per_Device",
        "Activity_Share_Percentage",
        "Activity_Score",
        "Activity_Category",
    }

    assert expected_columns.issubset(
        zone_summary.columns
    )

def test_source_data_integrity(sample_gps_data):
    """Ensure retail analysis does not modify source data."""

    original = sample_gps_data.copy(deep=True)

    analyze_retail_mobility(sample_gps_data)

    pd.testing.assert_frame_equal(
        sample_gps_data,
        original,
    )