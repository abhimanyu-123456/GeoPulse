
"""
GeoPulse - Advanced GPS Validation Dashboard

Provides interactive GPS data quality analysis, validation
metrics, detailed reports, and multi-format report downloads.

Supported export formats:
    - CSV
    - JSON
    - TXT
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
        format_percentage(
            report["completeness_percentage"]
        ),
    )

    col3.metric(
        "Diagnostic Quality Score",
        format_percentage(
            report["quality_score"]
        ),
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

            rows.append(
                {
                    "Category": category,
                    "Validation Check": name,
                    "Invalid Records": result["invalid_count"],
                    "Status": result["status"],
                }
            )

    if "timestamps" in report:

        timestamp_result = report["timestamps"]

        rows.append(
            {
                "Category": "Temporal Validation",
                "Validation Check": "Timestamp",
                "Invalid Records": timestamp_result[
                    "invalid_count"
                ],
                "Status": timestamp_result["status"],
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "Category",
            "Validation Check",
            "Invalid Records",
            "Status",
        ],
    )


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

    elif validation_df.empty:

        st.info("No validation checks are available.")

    else:

        st.success(
            "All configured validation checks passed."
        )

    st.download_button(
        label="Download Detailed Validation Table",
        data=validation_df.to_csv(index=False),
        file_name="geopulse_gps_validation.csv",
        mime="text/csv",
        key="gps_validation_download",
    )


def display_report_downloads(source_df, dataset_name):
    """Display advanced GPS validation report download options."""

    from .validation_export import (
        create_export_report,
        export_report_as_csv,
        export_report_as_json,
        export_report_as_text,
    )

    st.subheader("Advanced Validation Report Downloads")

    st.write(
        "Generate and download detailed data quality reports "
        "for the selected GPS dataset."
    )

    if source_df.empty:

        st.warning(
            "Report generation requires a non-empty dataset."
        )

        return

    try:

        report = create_export_report(
            source_df,
            dataset_name,
        )

        csv_report = export_report_as_csv(report)

        json_report = export_report_as_json(report)

        text_report = export_report_as_text(report)

    except (ValueError, TypeError, KeyError) as error:

        st.error(
            f"Unable to generate reports: {error}"
        )

        return

    summary = report["summary"]

    overall_status = report["overall_status"]

    st.markdown("#### Report Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Checks",
        summary["total_checks"],
    )

    col2.metric(
        "Passed Checks",
        summary["passed_checks"],
    )

    col3.metric(
        "Failed Checks",
        summary["failed_checks"],
    )

    col4.metric(
        "Unavailable Checks",
        summary["unavailable_checks"],
    )

    if overall_status == "Passed":

        st.success(
            "Overall validation status: Passed"
        )

    elif overall_status == "Review Required":

        st.warning(
            "Overall validation status: Review Required"
        )

    else:

        st.info(
            f"Overall validation status: {overall_status}"
        )

    with st.expander("View Report Information"):

        metadata = report["metadata"]

        st.write(
            f"Project: {metadata['project']}"
        )

        st.write(
            f"Dataset: {metadata['dataset_name']}"
        )

        st.write(
            f"Generated at: {metadata['generated_at']}"
        )

        st.write(
            f"Data type: {metadata['data_type']}"
        )

    st.markdown("#### Download Report")

    filename_prefix = (
        dataset_name.lower()
        .strip()
        .replace(" ", "_")
    )

    csv_col, json_col, text_col = st.columns(3)

    with csv_col:

        st.download_button(
            label="Download CSV",
            data=csv_report,
            file_name=f"{filename_prefix}_validation.csv",
            mime="text/csv",
            key="advanced_validation_csv",
        )

        st.caption(
            "Suitable for Excel and data analysis."
        )

    with json_col:

        st.download_button(
            label="Download JSON",
            data=json_report,
            file_name=f"{filename_prefix}_validation.json",
            mime="application/json",
            key="advanced_validation_json",
        )

        st.caption(
            "Suitable for application integration."
        )

    with text_col:

        st.download_button(
            label="Download TXT",
            data=text_report,
            file_name=f"{filename_prefix}_validation.txt",
            mime="text/plain",
            key="advanced_validation_text",
        )

        st.caption(
            "Suitable for documentation and review."
        )

    with st.expander("Preview Validation Report"):

        st.code(
            text_report,
            language="text",
        )

    st.caption(
        "Reports describe the quality of synthetic GPS data "
        "and do not certify real-world positional accuracy."
    )


def display_gps_validation(data):
    """Render the complete advanced GPS validation dashboard."""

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

    st.divider()

    display_report_downloads(
        source_df,
        selected_dataset,
    )

    st.caption(
        "The diagnostic quality score evaluates available "
        "data fields and does not establish real-world GPS accuracy."
    )
