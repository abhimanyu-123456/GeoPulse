
"""
GeoPulse - Retail Mobility Dashboard Tests

Tests dashboard filtering, geographical visualization,
summary metrics, ranking displays, CSV exports,
and handling of unavailable GPS datasets.
"""

import io
from unittest.mock import MagicMock

import pandas as pd
import pytest

from dashboard.components import retail_mobility_view as view


@pytest.fixture
def sample_zones():
    """Create representative geographical activity zones."""

    return pd.DataFrame(
        {
            "Zone_Rank": [1, 2, 3, 4],
            "Zone_ID": ["A", "B", "C", "D"],
            "Center_Latitude": [
                23.251,
                23.261,
                23.271,
                23.281,
            ],
            "Center_Longitude": [
                77.411,
                77.421,
                77.431,
                77.441,
            ],
            "Total_Observations": [150, 100, 50, 20],
            "Unique_Devices": [100, 70, 30, 10],
            "Observations_Per_Device": [
                1.50,
                1.43,
                1.67,
                2.00,
            ],
            "Activity_Share_Percentage": [
                46.875,
                31.25,
                15.625,
                6.25,
            ],
            "Activity_Score": [100, 68.67, 31.33, 11.33],
            "Activity_Category": [
                "High Activity",
                "Moderate Activity",
                "Low Activity",
                "Low Activity",
            ],
        }
    )


@pytest.fixture
def mock_streamlit(monkeypatch):
    """Replace Streamlit rendering with a test mock."""

    mock = MagicMock()

    monkeypatch.setattr(view, "st", mock)

    return mock


def test_activity_color_categories():
    """Verify every activity category has a display color."""

    assert set(view.ACTIVITY_COLORS) == {
        "High Activity",
        "Moderate Activity",
        "Low Activity",
    }


def test_filter_all_categories(sample_zones):
    """Ensure all categories can be displayed together."""

    result = view.filter_activity_zones(
        sample_zones,
        list(view.ACTIVITY_COLORS),
        minimum_devices=1,
    )

    assert len(result) == 4


@pytest.mark.parametrize(
    "category, expected_count",
    [
        ("High Activity", 1),
        ("Moderate Activity", 1),
        ("Low Activity", 2),
    ],
)
def test_filter_single_category(
    sample_zones,
    category,
    expected_count,
):
    """Verify individual activity category filters."""

    result = view.filter_activity_zones(
        sample_zones,
        [category],
        minimum_devices=1,
    )

    assert len(result) == expected_count

    assert (
        result["Activity_Category"] == category
    ).all()


def test_filter_multiple_categories(sample_zones):
    """Verify multiple categories can be selected."""

    result = view.filter_activity_zones(
        sample_zones,
        ["High Activity", "Moderate Activity"],
        minimum_devices=1,
    )

    assert len(result) == 2
    assert result["Zone_ID"].tolist() == ["A", "B"]


@pytest.mark.parametrize(
    "minimum_devices, expected_count",
    [
        (1, 4),
        (30, 3),
        (70, 2),
        (100, 1),
        (101, 0),
    ],
)
def test_minimum_device_filter(
    sample_zones,
    minimum_devices,
    expected_count,
):
    """Verify minimum unique device filtering."""

    result = view.filter_activity_zones(
        sample_zones,
        list(view.ACTIVITY_COLORS),
        minimum_devices,
    )

    assert len(result) == expected_count

    assert (
        result["Unique_Devices"] >= minimum_devices
    ).all()


def test_combined_filters(sample_zones):
    """Verify category and device filters work together."""

    result = view.filter_activity_zones(
        sample_zones,
        ["Low Activity"],
        minimum_devices=20,
    )

    assert len(result) == 1
    assert result.iloc[0]["Zone_ID"] == "C"


def test_empty_category_selection(sample_zones):
    """Ensure clearing all categories returns no zones."""

    result = view.filter_activity_zones(
        sample_zones,
        [],
        minimum_devices=1,
    )

    assert result.empty


def test_filter_preserves_original_rank(sample_zones):
    """Ensure filtering does not recalculate zone rankings."""

    result = view.filter_activity_zones(
        sample_zones,
        ["Low Activity"],
        minimum_devices=1,
    )

    assert result["Zone_Rank"].tolist() == [3, 4]


def test_filter_resets_dataframe_index(sample_zones):
    """Ensure filtered tables have a clean index."""

    result = view.filter_activity_zones(
        sample_zones,
        ["Low Activity"],
        minimum_devices=1,
    )

    assert result.index.tolist() == [0, 1]


def test_filter_preserves_source_data(sample_zones):
    """Ensure dashboard filtering does not mutate input data."""

    original = sample_zones.copy(deep=True)

    view.filter_activity_zones(
        sample_zones,
        ["High Activity"],
        minimum_devices=50,
    )

    pd.testing.assert_frame_equal(
        sample_zones,
        original,
    )


def test_retail_summary_metrics(mock_streamlit):
    """Verify all four summary metrics are displayed."""

    columns = [MagicMock() for _ in range(4)]

    mock_streamlit.columns.return_value = columns

    summary = {
        "total_zones": 4,
        "total_observations": 320,
        "high_activity_zones": 1,
        "highest_activity_score": 100.0,
    }

    view.display_retail_metrics(summary)

    columns[0].metric.assert_called_once_with(
        "Total Activity Zones",
        "4",
    )

    columns[1].metric.assert_called_once_with(
        "GPS Observations",
        "320",
    )

    columns[2].metric.assert_called_once_with(
        "High Activity Zones",
        1,
    )

    columns[3].metric.assert_called_once_with(
        "Highest Activity Score",
        "100.00",
    )


def test_activity_map_rendering(
    sample_zones,
    mock_streamlit,
):
    """Verify the geographical map is generated."""

    view.display_activity_map(sample_zones)

    mock_streamlit.plotly_chart.assert_called_once()

    figure = (
        mock_streamlit.plotly_chart.call_args.args[0]
    )

    total_markers = sum(
        len(trace.lat)
        for trace in figure.data
    )

    assert total_markers == len(sample_zones)


def test_empty_activity_map(
    sample_zones,
    mock_streamlit,
):
    """Ensure empty map results display an information message."""

    view.display_activity_map(
        sample_zones.iloc[:0]
    )

    mock_streamlit.info.assert_called_once()
    mock_streamlit.plotly_chart.assert_not_called()


def test_activity_distribution(
    sample_zones,
    mock_streamlit,
):
    """Verify activity distribution chart generation."""

    view.display_activity_distribution(sample_zones)

    mock_streamlit.plotly_chart.assert_called_once()

    figure = (
        mock_streamlit.plotly_chart.call_args.args[0]
    )

    total_zones = sum(
        sum(trace.y)
        for trace in figure.data
    )

    assert total_zones == 4


def test_zone_rankings(
    sample_zones,
    mock_streamlit,
):
    """Verify geographical rankings are displayed."""

    mock_streamlit.selectbox.return_value = 5

    view.display_zone_rankings(sample_zones)

    mock_streamlit.dataframe.assert_called_once()
    mock_streamlit.plotly_chart.assert_called_once()

    displayed_data = (
        mock_streamlit.dataframe.call_args.args[0]
    )

    assert displayed_data["Zone_Rank"].tolist() == [
        1, 2, 3, 4
    ]


def test_empty_zone_rankings(
    sample_zones,
    mock_streamlit,
):
    """Ensure empty rankings are handled safely."""

    view.display_zone_rankings(
        sample_zones.iloc[:0]
    )

    mock_streamlit.info.assert_called_once()
    mock_streamlit.dataframe.assert_not_called()


def test_retail_csv_download(
    sample_zones,
    mock_streamlit,
):
    """Verify downloadable CSV contains correct zone data."""

    view.display_retail_download(sample_zones)

    mock_streamlit.download_button.assert_called_once()

    arguments = (
        mock_streamlit.download_button.call_args.kwargs
    )

    assert arguments["file_name"] == (
        "geopulse_retail_mobility.csv"
    )

    assert arguments["mime"] == "text/csv"

    exported_data = pd.read_csv(
        io.BytesIO(arguments["data"])
    )

    assert len(exported_data) == 4

    assert exported_data["Zone_ID"].tolist() == [
        "A", "B", "C", "D"
    ]

    assert exported_data["Unique_Devices"].sum() == 210


def test_filtered_csv_download(
    sample_zones,
    mock_streamlit,
):
    """Ensure exports contain only selected geographical zones."""

    filtered = view.filter_activity_zones(
        sample_zones,
        ["High Activity"],
        minimum_devices=1,
    )

    view.display_retail_download(filtered)

    arguments = (
        mock_streamlit.download_button.call_args.kwargs
    )

    exported_data = pd.read_csv(
        io.BytesIO(arguments["data"])
    )

    assert len(exported_data) == 1
    assert exported_data.iloc[0]["Zone_ID"] == "A"


def test_empty_csv_download(
    sample_zones,
    mock_streamlit,
):
    """Ensure empty results do not generate a download."""

    view.display_retail_download(
        sample_zones.iloc[:0]
    )

    mock_streamlit.info.assert_called_once()

    mock_streamlit.download_button.assert_not_called()


def test_missing_gps_datasets(mock_streamlit):
    """Ensure missing datasets display a warning."""

    view.display_retail_mobility({})

    mock_streamlit.warning.assert_called_once()


def test_empty_gps_datasets(mock_streamlit):
    """Ensure empty datasets are handled gracefully."""

    data = {
        "raw_gps": pd.DataFrame(),
        "movement_metrics": pd.DataFrame(),
    }

    view.display_retail_mobility(data)

    mock_streamlit.warning.assert_called_once()


def test_analysis_error_handling(
    monkeypatch,
    mock_streamlit,
):
    """Ensure analysis errors are reported to dashboard users."""

    source_data = pd.DataFrame(
        {"DeviceID": ["D001"]}
    )

    mock_streamlit.select_slider.return_value = 0.01

    def failing_analysis(*args, **kwargs):
        raise ValueError("Missing GPS coordinates")

    monkeypatch.setattr(
        view,
        "analyze_retail_mobility",
        failing_analysis,
    )

    view.display_retail_mobility(
        {"raw_gps": source_data}
    )

    mock_streamlit.error.assert_called_once_with(
        "Retail mobility analysis failed: "
        "Missing GPS coordinates"
    )
