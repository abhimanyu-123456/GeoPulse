
"""
GeoPulse - Retail Mobility Analytics

Identifies geographical activity zones using synthetic
GPS observations and device-level activity indicators.

The results provide an exploratory foundation for
hyper-local retail mobility analysis.
"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "DeviceID",
    "Latitude",
    "Longitude",
}

def prepare_retail_data(dataframe):
    """Validate and prepare GPS observations for analysis."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    missing_columns = REQUIRED_COLUMNS.difference(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    data = dataframe.copy()

    data["Latitude"] = pd.to_numeric(
        data["Latitude"],
        errors="coerce",
    )

    data["Longitude"] = pd.to_numeric(
        data["Longitude"],
        errors="coerce",
    )

    valid_coordinates = (
        data["Latitude"].between(-90, 90)
        & data["Longitude"].between(-180, 180)
    )

    valid_devices = (
        data["DeviceID"].notna()
        & data["DeviceID"].astype(str).str.strip().ne("")
    )

    data = data.loc[
        valid_coordinates & valid_devices
    ].copy()

    if "Timestamp" in data.columns:
        data["Timestamp"] = pd.to_datetime(
            data["Timestamp"],
            errors="coerce",
            utc=True,
        )

    data = data.drop_duplicates()

    if data.empty:
        raise ValueError(
            "No valid GPS observations available."
        )

    return data.reset_index(drop=True)

def assign_geographical_zones(dataframe, grid_size=0.01):
    """Assign GPS observations to geographical grid cells."""

    if not np.isfinite(grid_size) or not 0 < grid_size <= 1:
        raise ValueError(
            "Grid size must be greater than 0 "
            "and less than or equal to 1 degree."
        )

    data = prepare_retail_data(dataframe)

    data["Latitude_Zone"] = np.floor(
        data["Latitude"] / grid_size
    ).astype(int)

    data["Longitude_Zone"] = np.floor(
        data["Longitude"] / grid_size
    ).astype(int)

    data["Zone_ID"] = (
        data["Latitude_Zone"].astype(str)
        + "_"
        + data["Longitude_Zone"].astype(str)
    )

    return data

def calculate_zone_activity(dataframe, grid_size=0.01):
    """Calculate GPS activity statistics for each zone."""

    data = assign_geographical_zones(
        dataframe,
        grid_size,
    )

    zone_summary = (
        data.groupby("Zone_ID", as_index=False)
        .agg(
            Center_Latitude=("Latitude", "mean"),
            Center_Longitude=("Longitude", "mean"),
            Total_Observations=("DeviceID", "size"),
            Unique_Devices=("DeviceID", "nunique"),
        )
    )

    zone_summary["Observations_Per_Device"] = (
        zone_summary["Total_Observations"]
        / zone_summary["Unique_Devices"]
    ).round(2)

    total_observations = (
        zone_summary["Total_Observations"].sum()
    )

    zone_summary["Activity_Share_Percentage"] = (
        zone_summary["Total_Observations"]
        / total_observations
        * 100
    ).round(2)

    return zone_summary

def calculate_activity_score(zone_summary):
    """Calculate a relative activity score for each zone."""

    if zone_summary.empty:
        raise ValueError("Zone summary cannot be empty.")

    data = zone_summary.copy()

    maximum_observations = (
        data["Total_Observations"].max()
    )

    maximum_devices = (
        data["Unique_Devices"].max()
    )

    if maximum_observations <= 0 or maximum_devices <= 0:
        raise ValueError(
            "Zone activity counts must be positive."
        )

    observation_score = (
        data["Total_Observations"]
        / maximum_observations
    )

    device_score = (
        data["Unique_Devices"]
        / maximum_devices
    )

    data["Activity_Score"] = (
        (
            observation_score * 0.40
            + device_score * 0.60
        )
        * 100
    ).round(2)

    return data

def classify_activity_zones(zone_summary):
    """Classify zones using relative GPS activity scores."""

    data = zone_summary.copy()

    conditions = [
        data["Activity_Score"] >= 75,
        data["Activity_Score"] >= 40,
    ]

    categories = [
        "High Activity",
        "Moderate Activity",
    ]

    data["Activity_Category"] = np.select(
        conditions,
        categories,
        default="Low Activity",
    )

    return data

def rank_activity_zones(zone_summary):
    """Rank geographical zones by their activity scores."""

    data = zone_summary.sort_values(
        by=[
            "Activity_Score",
            "Unique_Devices",
            "Total_Observations",
            "Zone_ID",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    data.insert(
        0,
        "Zone_Rank",
        range(1, len(data) + 1),
    )

    return data

def analyze_retail_mobility(dataframe, grid_size=0.01):
    """Execute the complete retail mobility analysis."""

    zone_summary = calculate_zone_activity(
        dataframe,
        grid_size,
    )

    zone_summary = calculate_activity_score(
        zone_summary
    )

    zone_summary = classify_activity_zones(
        zone_summary
    )

    zone_summary = rank_activity_zones(
        zone_summary
    )

    return zone_summary

def get_high_activity_zones(zone_summary, top_n=10):
    """Return the highest-ranked high-activity zones."""

    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError(
            "top_n must be a positive integer."
        )

    high_activity = zone_summary[
        zone_summary["Activity_Category"]
        == "High Activity"
    ]

    return high_activity.sort_values(
        "Zone_Rank"
    ).head(top_n).reset_index(drop=True)

def generate_retail_summary(zone_summary):
    """Generate overall geographical activity statistics."""

    if zone_summary.empty:
        raise ValueError("Zone summary cannot be empty.")

    category_counts = (
        zone_summary["Activity_Category"]
        .value_counts()
    )

    top_zone = zone_summary.sort_values(
        "Zone_Rank"
    ).iloc[0]

    return {
        "total_zones": int(len(zone_summary)),
        "total_observations": int(
            zone_summary["Total_Observations"].sum()
        ),
        "high_activity_zones": int(
            category_counts.get("High Activity", 0)
        ),
        "moderate_activity_zones": int(
            category_counts.get("Moderate Activity", 0)
        ),
        "low_activity_zones": int(
            category_counts.get("Low Activity", 0)
        ),
        "highest_activity_zone": str(
            top_zone["Zone_ID"]
        ),
        "highest_activity_score": float(
            top_zone["Activity_Score"]
        ),
        "limitations": (
            "Activity scores are relative indicators "
            "derived from synthetic GPS observations. "
            "They do not measure actual retail footfall, "
            "customer demand, or commercial profitability."
        ),
    }