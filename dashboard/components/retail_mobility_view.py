
"""
GeoPulse - Retail Mobility Dashboard

Interactive geographical activity visualization,
zone filtering, activity rankings, summary metrics,
and downloadable retail mobility reports.

All insights are derived from synthetic GPS data.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from geopulse.analytics.retail_mobility import (
    analyze_retail_mobility,
    generate_retail_summary,
)

ACTIVITY_COLORS = {
    "High Activity": "#DC3545",
    "Moderate Activity": "#F0AD4E",
    "Low Activity": "#28A745",
}

def display_retail_metrics(summary):
    """Display overall geographical activity indicators."""

    st.subheader("Retail Mobility Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Activity Zones",
        f"{summary['total_zones']:,}",
    )

    col2.metric(
        "GPS Observations",
        f"{summary['total_observations']:,}",
    )

    col3.metric(
        "High Activity Zones",
        summary["high_activity_zones"],
    )

    col4.metric(
        "Highest Activity Score",
        f"{summary['highest_activity_score']:.2f}",
    )

    st.caption(
        "Activity scores are relative to the analyzed dataset."
    )

def filter_activity_zones(
    zone_summary,
    selected_categories,
    minimum_devices,
):
    """Filter geographical zones by activity and device count."""

    filtered_data = zone_summary[
        zone_summary["Activity_Category"].isin(
            selected_categories
        )
        & (
            zone_summary["Unique_Devices"]
            >= minimum_devices
        )
    ].copy()

    return filtered_data.reset_index(drop=True)

def display_activity_map(zone_summary):
    """Render an interactive geographical activity map."""

    st.subheader("Geographical Activity Map")

    if zone_summary.empty:

        st.info(
            "No geographical zones match the selected filters."
        )

        return

    figure = px.scatter_mapbox(
        zone_summary,
        lat="Center_Latitude",
        lon="Center_Longitude",
        color="Activity_Category",
        size="Unique_Devices",
        color_discrete_map=ACTIVITY_COLORS,
        hover_name="Zone_ID",
        hover_data={
            "Zone_Rank": True,
            "Total_Observations": True,
            "Unique_Devices": True,
            "Activity_Score": ":.2f",
            "Center_Latitude": ":.4f",
            "Center_Longitude": ":.4f",
        },
        zoom=10,
        height=550,
        size_max=35,
    )

    figure.update_layout(
        mapbox_style="open-street-map",
        margin={
            "r": 0,
            "t": 10,
            "l": 0,
            "b": 0,
        },
        legend_title_text="Activity Level",
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        key="retail_activity_map",
    )

    st.caption(
        "Markers represent average GPS observation locations "
        "within geographical zones. Marker size represents "
        "the number of unique observed devices."
    )

def display_activity_distribution(zone_summary):
    """Visualize the distribution of activity categories."""

    st.subheader("Activity Zone Distribution")

    category_counts = (
        zone_summary["Activity_Category"]
        .value_counts()
        .rename_axis("Activity Category")
        .reset_index(name="Number of Zones")
    )

    figure = px.bar(
        category_counts,
        x="Activity Category",
        y="Number of Zones",
        color="Activity Category",
        color_discrete_map=ACTIVITY_COLORS,
        text="Number of Zones",
    )

    figure.update_layout(
        showlegend=False,
        xaxis_title="Activity Level",
        yaxis_title="Number of Zones",
        height=350,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        key="retail_activity_distribution",
    )

def display_zone_rankings(zone_summary):
    """Display the highest-ranked geographical zones."""

    st.subheader("Geographical Activity Rankings")

    if zone_summary.empty:

        st.info("No zones are available for ranking.")

        return

    top_n = st.selectbox(
        "Number of ranked zones",
        options=[5, 10, 20, 50],
        index=1,
        key="retail_top_n",
    )

    ranked_zones = (
        zone_summary.sort_values("Zone_Rank")
        .head(top_n)
    )

    display_columns = [
        "Zone_Rank",
        "Zone_ID",
        "Total_Observations",
        "Unique_Devices",
        "Observations_Per_Device",
        "Activity_Share_Percentage",
        "Activity_Score",
        "Activity_Category",
    ]

    st.dataframe(
        ranked_zones[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    figure = px.bar(
        ranked_zones.sort_values("Activity_Score"),
        x="Activity_Score",
        y="Zone_ID",
        color="Activity_Category",
        color_discrete_map=ACTIVITY_COLORS,
        orientation="h",
        hover_data=[
            "Unique_Devices",
            "Total_Observations",
            "Zone_Rank",
        ],
    )

    figure.update_layout(
        xaxis_title="Relative Activity Score",
        yaxis_title="Geographical Zone",
        xaxis_range=[0, 100],
        height=max(350, len(ranked_zones) * 25),
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        key="retail_zone_rankings",
    )

def display_retail_download(zone_summary):
    """Provide a downloadable geographical activity report."""

    st.subheader("Download Retail Mobility Report")

    if zone_summary.empty:

        st.info("No filtered zones are available for export.")

        return

    csv_data = zone_summary.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Retail Mobility CSV",
        data=csv_data,
        file_name="geopulse_retail_mobility.csv",
        mime="text/csv",
        key="retail_mobility_download",
    )

    st.caption(
        f"The report contains {len(zone_summary):,} "
        "geographical zones matching the selected filters."
    )

def display_retail_mobility(data):
    """Render the complete retail mobility dashboard."""

    st.header("Hyper-Local Retail Mobility Analytics")

    st.write(
        "Explore geographical GPS activity patterns, "
        "relative activity levels, and potential areas "
        "for further retail mobility investigation."
    )

    source_data = data.get("raw_gps")

    if (
        not isinstance(source_data, pd.DataFrame)
        or source_data.empty
    ):

        source_data = data.get("movement_metrics")

    if (
        not isinstance(source_data, pd.DataFrame)
        or source_data.empty
    ):

        st.warning(
            "No GPS observations are available "
            "for retail mobility analysis."
        )

        return

    st.subheader("Geographical Analysis Settings")

    grid_size = st.select_slider(
        "Geographical grid size (degrees)",
        options=[0.005, 0.01, 0.02, 0.05],
        value=0.01,
        key="retail_grid_size",
    )

    st.caption(
        "Smaller grid sizes provide more detailed zones. "
        "Larger grid sizes combine observations across "
        "wider geographical areas."
    )

    try:

        zone_summary = analyze_retail_mobility(
            source_data,
            grid_size=grid_size,
        )

        summary = generate_retail_summary(
            zone_summary
        )

    except (ValueError, TypeError, KeyError) as error:

        st.error(
            f"Retail mobility analysis failed: {error}"
        )

        return

    display_retail_metrics(summary)

    st.divider()

    display_activity_distribution(zone_summary)

    st.divider()

    st.subheader("Activity Zone Filters")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_categories = st.multiselect(
            "Activity categories",
            options=list(ACTIVITY_COLORS),
            default=list(ACTIVITY_COLORS),
            key="retail_activity_categories",
        )

    with filter_col2:

        minimum_devices = st.number_input(
            "Minimum unique devices",
            min_value=1,
            max_value=int(
                zone_summary["Unique_Devices"].max()
            ),
            value=1,
            step=1,
            key="retail_minimum_devices",
        )

    filtered_zones = filter_activity_zones(
        zone_summary,
        selected_categories,
        minimum_devices,
    )

    st.write(
        f"Displaying {len(filtered_zones):,} of "
        f"{len(zone_summary):,} geographical zones."
    )

    display_activity_map(filtered_zones)

    st.divider()

    display_zone_rankings(filtered_zones)

    st.divider()

    display_retail_download(filtered_zones)

    with st.expander("Methodology and Limitations"):

        st.markdown(
            """
            **Activity scoring methodology**

            - Unique device contribution: 60%.
            - GPS observation contribution: 40%.
            - High activity: score of 75 or above.
            - Moderate activity: score of 40 to below 75.
            - Low activity: score below 40.

            Scores and rankings are calculated before
            applying the display filters.
            """
        )

        st.warning(summary["limitations"])

    st.caption(
        "GeoPulse retail mobility analytics is an "
        "exploratory analysis of synthetic GPS data."
    )