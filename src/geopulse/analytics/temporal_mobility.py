
"""
GeoPulse - Temporal Mobility Analytics

Analyzes GPS activity across hours, dates,
weekdays, weekends, and daily time periods.

Provides exploratory temporal mobility insights
for potential hyper-local retail applications.
"""

import pandas as pd


REQUIRED_COLUMNS = {
    "DeviceID",
    "Timestamp",
}

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

PERIOD_ORDER = [
    "Morning",
    "Afternoon",
    "Evening",
    "Night",
]


def prepare_temporal_data(dataframe):
    """Validate and prepare GPS timestamps for analysis."""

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

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        errors="coerce",
    )

    valid_devices = (
        data["DeviceID"].notna()
        & data["DeviceID"].astype(str).str.strip().ne("")
    )

    valid_timestamps = data["Timestamp"].notna()

    data = data.loc[
        valid_devices & valid_timestamps
    ].copy()

    data = data.drop_duplicates()

    if data.empty:
        raise ValueError(
            "No valid temporal GPS observations available."
        )

    if data["Timestamp"].dt.tz is not None:
        data["Timestamp"] = (
            data["Timestamp"]
            .dt.tz_convert("Asia/Kolkata")
        )

    return data.reset_index(drop=True)


def classify_time_period(hour):
    """Classify an hour into a daily activity period."""

    if not 0 <= hour <= 23:
        raise ValueError(
            "Hour must be between 0 and 23."
        )

    if 6 <= hour < 12:
        return "Morning"

    if 12 <= hour < 17:
        return "Afternoon"

    if 17 <= hour < 21:
        return "Evening"

    return "Night"


def extract_temporal_features(dataframe):
    """Extract time-related GPS observation features."""

    data = prepare_temporal_data(dataframe)

    data["Date"] = data["Timestamp"].dt.date

    data["Hour"] = data["Timestamp"].dt.hour

    data["Day_of_Week"] = (
        data["Timestamp"].dt.day_name()
    )

    data["Is_Weekend"] = (
        data["Timestamp"].dt.dayofweek >= 5
    )

    data["Day_Type"] = data["Is_Weekend"].map(
        {
            True: "Weekend",
            False: "Weekday",
        }
    )

    data["Time_Period"] = (
        data["Hour"].apply(classify_time_period)
    )

    return data


def aggregate_temporal_activity(dataframe, group_column):
    """Calculate observation and device activity statistics."""

    summary = (
        dataframe.groupby(group_column)
        .agg(
            Total_Observations=("DeviceID", "size"),
            Unique_Devices=("DeviceID", "nunique"),
        )
        .reset_index()
    )

    total_observations = (
        summary["Total_Observations"].sum()
    )

    summary["Activity_Share_Percentage"] = (
        summary["Total_Observations"]
        / total_observations
        * 100
    ).round(2)

    return summary


def calculate_hourly_activity(dataframe):
    """Calculate GPS activity across all 24 hours."""

    data = extract_temporal_features(dataframe)

    summary = aggregate_temporal_activity(
        data,
        "Hour",
    )

    summary = (
        summary.set_index("Hour")
        .reindex(range(24), fill_value=0)
        .reset_index()
    )

    summary["Hour_Label"] = summary["Hour"].apply(
        lambda hour: f"{hour:02d}:00"
    )

    return summary


def calculate_daily_activity(dataframe):
    """Calculate GPS activity for each observed date."""

    data = extract_temporal_features(dataframe)

    summary = aggregate_temporal_activity(
        data,
        "Date",
    )

    return summary.sort_values(
        "Date"
    ).reset_index(drop=True)


def calculate_weekday_activity(dataframe):
    """Calculate activity across the seven weekdays."""

    data = extract_temporal_features(dataframe)

    summary = aggregate_temporal_activity(
        data,
        "Day_of_Week",
    )

    summary = (
        summary.set_index("Day_of_Week")
        .reindex(WEEKDAY_ORDER, fill_value=0)
        .reset_index()
    )

    return summary


def calculate_period_activity(dataframe):
    """Calculate activity across daily time periods."""

    data = extract_temporal_features(dataframe)

    summary = aggregate_temporal_activity(
        data,
        "Time_Period",
    )

    summary = (
        summary.set_index("Time_Period")
        .reindex(PERIOD_ORDER, fill_value=0)
        .reset_index()
    )

    return summary


def compare_weekday_weekend(dataframe):
    """Compare weekday and weekend observation activity."""

    data = extract_temporal_features(dataframe)

    summary = (
        data.groupby("Day_Type")
        .agg(
            Total_Observations=("DeviceID", "size"),
            Unique_Devices=("DeviceID", "nunique"),
            Observed_Days=("Date", "nunique"),
        )
        .reindex(
            ["Weekday", "Weekend"],
            fill_value=0,
        )
        .reset_index()
    )

    observed_days = summary["Observed_Days"].replace(
        0,
        float("nan"),
    )

    summary["Average_Observations_Per_Day"] = (
        summary["Total_Observations"]
        / observed_days
    ).round(2)

    return summary


def identify_peak_activity_hours(dataframe, top_n=3):
    """Identify the hours with the most GPS observations."""

    if not isinstance(top_n, int) or not 1 <= top_n <= 24:
        raise ValueError(
            "top_n must be between 1 and 24."
        )

    hourly_activity = calculate_hourly_activity(
        dataframe
    )

    active_hours = hourly_activity[
        hourly_activity["Total_Observations"] > 0
    ]

    ranked_hours = active_hours.sort_values(
        by=[
            "Total_Observations",
            "Unique_Devices",
            "Hour",
        ],
        ascending=[False, False, True],
    )

    return ranked_hours.head(
        top_n
    ).reset_index(drop=True)


def generate_temporal_summary(dataframe):
    """Generate overall temporal mobility statistics."""

    data = extract_temporal_features(dataframe)

    peak_hours = identify_peak_activity_hours(
        data,
        top_n=1,
    )

    period_activity = calculate_period_activity(data)

    busiest_period = period_activity.sort_values(
        "Total_Observations",
        ascending=False,
        kind="stable",
    ).iloc[0]

    return {
        "total_observations": int(len(data)),
        "unique_devices": int(
            data["DeviceID"].nunique()
        ),
        "observed_days": int(
            data["Date"].nunique()
        ),
        "first_observation": str(
            data["Timestamp"].min()
        ),
        "last_observation": str(
            data["Timestamp"].max()
        ),
        "peak_activity_hour": int(
            peak_hours.iloc[0]["Hour"]
        ),
        "peak_hour_observations": int(
            peak_hours.iloc[0]["Total_Observations"]
        ),
        "busiest_time_period": str(
            busiest_period["Time_Period"]
        ),
        "weekday_observations": int(
            (~data["Is_Weekend"]).sum()
        ),
        "weekend_observations": int(
            data["Is_Weekend"].sum()
        ),
        "limitations": (
            "Temporal activity is based on synthetic GPS "
            "observations and does not establish actual "
            "customer visits, retail demand, or sales."
        ),
    }


def analyze_temporal_mobility(dataframe):
    """Execute the complete temporal mobility analysis."""

    return {
        "hourly_activity": calculate_hourly_activity(
            dataframe
        ),
        "daily_activity": calculate_daily_activity(
            dataframe
        ),
        "weekday_activity": calculate_weekday_activity(
            dataframe
        ),
        "period_activity": calculate_period_activity(
            dataframe
        ),
        "weekday_weekend": compare_weekday_weekend(
            dataframe
        ),
        "peak_hours": identify_peak_activity_hours(
            dataframe
        ),
        "summary": generate_temporal_summary(
            dataframe
        ),
    }
