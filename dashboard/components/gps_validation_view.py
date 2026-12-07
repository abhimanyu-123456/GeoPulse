
"""
GeoPulse - Advanced GPS Validation Dashboard

Displays GPS data quality metrics, coordinate validation,
movement measurement checks, and downloadable reports
using interactive Streamlit components.
"""

import pandas as pd
import streamlit as st

from .gps_validation import generate_validation_report


def format_percentage(value):
    """Format percentage values for dashboard metrics."""

    if value is None:
        return "N/A"

    return f"{value:.2f}%"


def display_quality_metrics(report):
    """Display the main dataset quality indicators."""

    st.subheader("Dataset Quality Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{report['total_records']:,}",
    )

    col2.metric(
        "Completeness",
        format_percentage(report["completeness_percentage"]),
    )

    col3.metric(
        "Diagnostic Quality Score",
        format_percentage(report["quality_score"]),
    )

    col4.metric(
        "Duplicate Rows",
        f"{report['duplicate_rows']:,}",
    )

    st.caption(
        f"Missing data values: {report['missing_values']:,}"
    )


def build_validation_table(report):
    """Convert validation results into a structured table."""

    rows = []

    validation_groups = {
        "Coordinates": report["coordinates"],
        "Movement Measurements": report["measurements"],
    }

    for category, results in validation_groups.items():

        for name, result in results.items():

            rows.append({
                "Category": category,
                "Validation Check": name,
                "Invalid Records": result["invalid_count"],
                "Status": result["status"],
            })

    if "timestamps" in report:

        timestamp_result = report["timestamps"]

        rows.append({
            "Category": "Temporal Validation",
            "Validation Check": "Timestamp",
            "Invalid Records": timestamp_result["invalid_count"],
            "Status": timestamp_result["status"],
        })

    return pd.DataFrame(rows)


def display_validation_details(report):
    """Display detailed GPS validation results."""

    st.subheader("Detailed Validation Report")

    validation_df = build_validation_table(report)

    st.dataframe(
        validation_df,
        use_container_width=True,
        hide_index=True,
    )

    failed_checks = validation_df[
        validation_df["Status"] == "Review Required"
    ]

    unavailable_checks = validation_df[
        validation_df["Status"] == "Not Available"
    ]

    if not failed_checks.empty:

        st.warning(
            f"{len(failed_checks)} validation checks "
            "require further investigation."
        )

    elif report["missing_values"] or report["duplicate_rows"]:

        st.warning(
            "Missing values or duplicate records were detected."
        )

    elif not unavailable_checks.empty:

        st.info(
            "Available checks passed, but some fields "
            "could not be validated."
        )

    else:

        st.success(
            "All configured validation checks passed."
        )

    st.download_button(
        label="Download Validation Report",
        data=validation_df.to_csv(index=False),
        file_name="geopulse_gps_validation.csv",
        mime="text/csv",
        key="gps_validation_download",
    )


def display_gps_validation(data):
    """Render the advanced GPS validation dashboard."""

    st.header("Advanced GPS Data Validation")

    st.write(
        "Evaluate the completeness and consistency of "
        "synthetic GPS observations and movement measurements."
    )

    available_datasets = {}

    dataset_options = {
        "Raw GPS Observations": "raw_gps",
        "Processed Movement Metrics": "movement_metrics",
    }

    for label, key in dataset_options.items():

        df = data.get(key)

        if isinstance(df, pd.DataFrame) and not df.empty:

            available_datasets[label] = df

    if not available_datasets:

        st.warning(
            "No GPS datasets are available for validation."
        )

        return

    selected_dataset = st.selectbox(
        "Select Dataset for Validation",
        options=list(available_datasets),
        key="gps_validation_dataset",
    )

    source_df = available_datasets[selected_dataset]

    report = generate_validation_report(source_df)

    display_quality_metrics(report)

    st.divider()

    display_validation_details(report)

    st.caption(
        "The diagnostic quality score evaluates available "
        "data fields and does not establish real-world GPS accuracy."
    )
