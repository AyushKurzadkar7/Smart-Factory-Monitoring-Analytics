import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Smart Factory Analytics",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "Thales_Group_Manufacturing.csv"
MODEL_PATH = BASE_DIR / "notebooks" / "isolation_forest_model.pkl"

FEATURES = [
    "Temperature_C",
    "Vibration_Hz",
    "Power_Consumption_kW",
    "Network_Latency_ms",
    "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%",
    "Production_Speed_units_per_hr",
    "Error_Rate_%"
]

RISK_FEATURES = [
    "Temperature_C",
    "Vibration_Hz",
    "Power_Consumption_kW",
    "Network_Latency_ms",
    "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%",
    "Error_Rate_%"
]

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.18);
    padding: 14px;
    border-radius: 10px;
}
div[data-testid="stPlotlyChart"] {border-radius: 10px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(path, modified_time):
    data = pd.read_csv(path)
    if "DateTime" in data.columns:
        parsed = pd.to_datetime(data["DateTime"], errors="coerce", dayfirst=True)
    elif {"Date", "Timestamp"}.issubset(data.columns):
        combined = data["Date"].astype(str).str.strip() + " " + data["Timestamp"].astype(str).str.strip()
        parsed = pd.to_datetime(combined, errors="coerce", dayfirst=True)
    else:
        parsed = pd.Series(pd.NaT, index=data.index)

    if parsed.isna().mean() > 0.5 and {"Date", "Timestamp"}.issubset(data.columns):
        combined = data["Date"].astype(str).str.strip() + " " + data["Timestamp"].astype(str).str.strip()
        parsed_alt = pd.to_datetime(combined, errors="coerce", format="mixed", dayfirst=True)
        if parsed_alt.notna().sum() > parsed.notna().sum():
            parsed = parsed_alt

    data["DateTime"] = parsed
    data["Repeated_Timestamp_Flag"] = False

    if "Machine_ID" in data.columns and data["DateTime"].notna().any():
        duplicate_key = data["Machine_ID"].astype(str) + "|" + data["DateTime"].astype(str)
        data["Repeated_Timestamp_Flag"] = duplicate_key.duplicated(keep=False) & data["DateTime"].notna()

    return data


@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


def numeric_features(data):
    result = data[FEATURES].copy()
    for column in FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


@st.cache_data
def add_anomaly_results(data, model_path, model_modified_time):
    model = load_model(model_path, model_modified_time)
    result = data.copy()
    feature_data = numeric_features(result)
    valid = feature_data.notna().all(axis=1)
    result["Anomaly_Status"] = "Not Scored"
    result["Anomaly_Score"] = np.nan
    result["Anomaly_Severity"] = "Not Scored"

    if valid.any():
        predictions = model.predict(feature_data.loc[valid])
        scores = model.decision_function(feature_data.loc[valid])
        result.loc[valid, "Anomaly_Status"] = np.where(predictions == -1, "Anomaly", "Normal")
        result.loc[valid, "Anomaly_Score"] = scores

        anomaly_mask = result["Anomaly_Status"].eq("Anomaly")
        anomaly_scores = result.loc[anomaly_mask, "Anomaly_Score"]
        if len(anomaly_scores):
            low_cut = anomaly_scores.quantile(0.33)
            high_cut = anomaly_scores.quantile(0.66)
            result.loc[anomaly_mask, "Anomaly_Severity"] = np.select(
                [
                    result.loc[anomaly_mask, "Anomaly_Score"] <= low_cut,
                    result.loc[anomaly_mask, "Anomaly_Score"] <= high_cut
                ],
                ["High", "Medium"],
                default="Low"
            )

        result.loc[result["Anomaly_Status"] == "Normal", "Anomaly_Severity"] = "Normal"

    return result


HEALTH_LIMITS = {
    "Temperature_C": (30.0, 75.0, "Temperature", "°C"),
    "Vibration_Hz": (0.1, 3.0, "Vibration", "Hz"),
    "Power_Consumption_kW": (1.5, 8.0, "Power consumption", "kW"),
    "Network_Latency_ms": (1.0, 30.0, "Network latency", "ms"),
    "Packet_Loss_%": (0.0, 2.5, "Packet loss", "%"),
    "Quality_Control_Defect_Rate_%": (0.0, 5.0, "Defect rate", "%"),
    "Production_Speed_units_per_hr": (200.0, 500.0, "Production speed", "units/hr"),
    "Error_Rate_%": (0.0, 7.5, "Error rate", "%")
}


def health_analysis(data):
    scored = data.copy()
    feature_data = numeric_features(scored)
    feature_scores = pd.DataFrame(index=scored.index)
    risk_flags = pd.DataFrame(index=scored.index)

    for column, (lower, upper, label, unit) in HEALTH_LIMITS.items():
        values = feature_data[column]
        span = max(upper - lower, 1e-9)
        below = (lower - values).clip(lower=0) / span
        above = (values - upper).clip(lower=0) / span
        normalized_deviation = (below + above).clip(0, 1)
        feature_scores[column] = (100 - normalized_deviation * 100).clip(0, 100)
        risk_flags[column] = ((values < lower) | (values > upper)).fillna(False)

    scored["Health_Score"] = feature_scores.mean(axis=1)
    scored["Out_Of_Range_Count"] = risk_flags.sum(axis=1)
    scored["Health_Status"] = np.select(
        [
            scored["Health_Score"] >= 80,
            scored["Health_Score"] >= 60
        ],
        ["Healthy", "Needs Attention"],
        default="Critical"
    )

    aggregation = {
        "Health_Score": ("Health_Score", "mean"),
        "Average_Production_Speed": ("Production_Speed_units_per_hr", "mean"),
        "Average_Defect_Rate": ("Quality_Control_Defect_Rate_%", "mean"),
        "Average_Error_Rate": ("Error_Rate_%", "mean"),
        "Average_Temperature": ("Temperature_C", "mean"),
        "Average_Vibration": ("Vibration_Hz", "mean"),
        "Average_Power": ("Power_Consumption_kW", "mean"),
        "Average_Network_Latency": ("Network_Latency_ms", "mean"),
        "Average_Packet_Loss": ("Packet_Loss_%", "mean"),
        "Records": ("Machine_ID", "size"),
        "Out_Of_Range_Readings": ("Out_Of_Range_Count", "sum")
    }

    machine_health = (
        scored.groupby("Machine_ID", dropna=False)
        .agg(**aggregation)
        .reset_index()
    )

    machine_health["Health_Status"] = np.select(
        [
            machine_health["Health_Score"] >= 80,
            machine_health["Health_Score"] >= 60
        ],
        ["Healthy", "Needs Attention"],
        default="Critical"
    )

    machine_health["Out_Of_Range_Rate_%"] = (
        machine_health["Out_Of_Range_Readings"] /
        (machine_health["Records"] * len(HEALTH_LIMITS)) * 100
    )

    return scored, machine_health


def recommendation_for_machine(row):
    recommendations = []

    checks = [
        ("Average_Temperature", "Temperature_C", "Check cooling and temperature control"),
        ("Average_Vibration", "Vibration_Hz", "Inspect vibration and mechanical alignment"),
        ("Average_Power", "Power_Consumption_kW", "Review power consumption and machine load"),
        ("Average_Network_Latency", "Network_Latency_ms", "Check network and communication delays"),
        ("Average_Packet_Loss", "Packet_Loss_%", "Investigate network packet loss"),
        ("Average_Defect_Rate", "Quality_Control_Defect_Rate_%", "Review quality-control settings"),
        ("Average_Error_Rate", "Error_Rate_%", "Investigate recurring process errors")
    ]

    for column, limit_key, message in checks:
        lower, upper, label, unit = HEALTH_LIMITS[limit_key]
        value = row[column]
        if pd.notna(value) and (value < lower or value > upper):
            recommendations.append(message)

    speed = row["Average_Production_Speed"]
    speed_lower, speed_upper, _, _ = HEALTH_LIMITS["Production_Speed_units_per_hr"]
    if pd.notna(speed) and speed < speed_lower:
        recommendations.append("Review production speed and operating conditions")

    if not recommendations:
        recommendations.append("Readings are within the configured project limits; continue routine monitoring")

    return "; ".join(recommendations)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()


try:
    df = load_data(
        str(DATA_PATH),
        DATA_PATH.stat().st_mtime
    )
except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.stop()

try:
    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime
    )
except Exception as error:
    st.error(f"Machine learning model loading failed: {error}")
    st.stop()


required_columns = [
    "Machine_ID", "Operation_Mode", "Temperature_C", "Vibration_Hz",
    "Power_Consumption_kW", "Network_Latency_ms", "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%", "Production_Speed_units_per_hr",
    "Error_Rate_%", "Efficiency_Status"
]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error("Required dataset columns are missing: " + ", ".join(missing_columns))
    st.stop()

df["Machine_ID"] = df["Machine_ID"].astype(str)

st.title("🏭 Smart Factory Monitoring System")
st.caption("Manufacturing Process Health & Operational Efficiency")

st.sidebar.title("Factory Navigation")
page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Factory Overview",
        "Machine Monitoring",
        "Production Analytics",
        "Anomaly Monitoring",
        "Machine Health",
        "Data Quality"
    ]
)

st.sidebar.divider()
st.sidebar.write("**Project Information**")
st.sidebar.write(f"Total Machines: {df['Machine_ID'].nunique():,}")
st.sidebar.write(f"Total Records: {len(df):,}")
st.sidebar.write("Model: Isolation Forest")

if df["DateTime"].notna().any():
    min_date = df["DateTime"].min().date()
    max_date = df["DateTime"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = df[
            df["DateTime"].dt.date.between(start_date, end_date)
        ].copy()
    else:
        filtered_df = df.copy()
else:
    filtered_df = df.copy()

if filtered_df.empty:
    st.warning("No records are available for the selected date range.")
    st.stop()

st.sidebar.caption(f"Showing {len(filtered_df):,} records")
st.success("Dataset and Isolation Forest model loaded successfully!")

if page == "Factory Overview":
    st.header("Factory Overview")

    total_records = len(filtered_df)
    total_machines = filtered_df["Machine_ID"].nunique()
    avg_speed = filtered_df["Production_Speed_units_per_hr"].mean()
    avg_defect = filtered_df["Quality_Control_Defect_Rate_%"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Production Records", f"{total_records:,}")
    col2.metric("Total Machines", total_machines)
    col3.metric("Average Production Speed", f"{avg_speed:.2f} units/hr")
    col4.metric("Average Defect Rate", f"{avg_defect:.2f}%")

    st.divider()

    left, right = st.columns(2)

    efficiency_counts = (
        filtered_df["Efficiency_Status"].value_counts()
        .rename_axis("Efficiency")
        .reset_index(name="Records")
    )
    fig_efficiency = px.pie(
        efficiency_counts,
        names="Efficiency",
        values="Records",
        hole=0.5,
        title="Efficiency Distribution"
    )
    left.plotly_chart(fig_efficiency, use_container_width=True)

    mode_counts = (
        filtered_df["Operation_Mode"].value_counts()
        .rename_axis("Operation Mode")
        .reset_index(name="Records")
    )
    fig_modes = px.pie(
        mode_counts,
        names="Operation Mode",
        values="Records",
        hole=0.5,
        title="Operation Mode Distribution"
    )
    right.plotly_chart(fig_modes, use_container_width=True)

    machine_speed = (
        filtered_df.groupby("Machine_ID")["Production_Speed_units_per_hr"]
        .mean().reset_index()
        .sort_values("Machine_ID")
    )
    fig_speed = px.bar(
        machine_speed,
        x="Machine_ID",
        y="Production_Speed_units_per_hr",
        title="Average Production Speed by Machine",
        labels={
            "Machine_ID": "Machine ID",
            "Production_Speed_units_per_hr": "Units per Hour"
        }
    )
    st.plotly_chart(fig_speed, width="stretch")

    if filtered_df["DateTime"].notna().any():
        daily = (
            filtered_df.dropna(subset=["DateTime"])
            .groupby(filtered_df.dropna(subset=["DateTime"])["DateTime"].dt.date)
            ["Production_Speed_units_per_hr"].mean()
            .rename("Average Production Speed").reset_index()
        )
        daily.columns = ["Date", "Average Production Speed"]
        fig_daily = px.line(
            daily.sort_values("Date"),
            x="Date",
            y="Average Production Speed",
            markers=True,
            title="Daily Average Production Trend"
        )
        st.plotly_chart(fig_daily, width="stretch")

elif page == "Machine Monitoring":
    st.header("Individual Machine Monitoring")

    selected_machine = st.selectbox(
        "Select Machine",
        sorted(filtered_df["Machine_ID"].dropna().unique())
    )
    machine_df = filtered_df[filtered_df["Machine_ID"] == selected_machine].copy()
    machine_df = machine_df.sort_values("DateTime", na_position="last")

    st.subheader(f"Machine {selected_machine} Performance")

    metric_columns = st.columns(3)
    metrics = [
        ("Average Temperature", "Temperature_C", "°C"),
        ("Average Vibration", "Vibration_Hz", "Hz"),
        ("Average Power", "Power_Consumption_kW", "kW"),
        ("Average Network Latency", "Network_Latency_ms", "ms"),
        ("Average Packet Loss", "Packet_Loss_%", "%"),
        ("Average Error Rate", "Error_Rate_%", "%")
    ]

    for index, (label, column, unit) in enumerate(metrics):
        metric_columns[index % 3].metric(
            label,
            f"{machine_df[column].mean():.2f} {unit}"
            if machine_df[column].notna().any() else "N/A"
        )

    st.divider()
    st.subheader("Sensor Measurements")

    sensor_options = [
        "Temperature_C", "Vibration_Hz", "Power_Consumption_kW",
        "Network_Latency_ms", "Packet_Loss_%",
        "Quality_Control_Defect_Rate_%", "Production_Speed_units_per_hr",
        "Error_Rate_%"
    ]
    selected_sensor = st.selectbox("Select Sensor", sensor_options)

    chart_data = machine_df.dropna(subset=["DateTime", selected_sensor])
    if chart_data.empty:
        st.warning("No valid timestamped readings are available for this sensor.")
    else:
        fig_sensor = px.line(
            chart_data,
            x="DateTime",
            y=selected_sensor,
            title=f"{selected_sensor} Over Time",
            markers=True
        )
        st.plotly_chart(fig_sensor, width="stretch")

    with st.expander("View Machine Records"):
        st.dataframe(machine_df.head(200), width="stretch")

elif page == "Production Analytics":
    st.header("Production Analytics")

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Average Production Speed",
        f"{filtered_df['Production_Speed_units_per_hr'].mean():.2f} units/hr"
    )
    col2.metric(
        "Average Defect Rate",
        f"{filtered_df['Quality_Control_Defect_Rate_%'].mean():.2f}%"
    )
    col3.metric(
        "Average Error Rate",
        f"{filtered_df['Error_Rate_%'].mean():.2f}%"
    )

    st.divider()
    left, right = st.columns(2)

    mode_production = (
        filtered_df.groupby("Operation_Mode")
        .agg(
            Average_Speed=("Production_Speed_units_per_hr", "mean"),
            Records=("Production_Speed_units_per_hr", "size")
        )
        .reset_index()
    )
    fig_mode = px.bar(
        mode_production,
        x="Operation_Mode",
        y="Average_Speed",
        color="Operation_Mode",
        hover_data=["Records"],
        title="Average Production Speed by Operation Mode",
        labels={"Average_Speed": "Units per Hour"}
    )
    left.plotly_chart(fig_mode, width="stretch")

    defect_analysis = (
        filtered_df.groupby("Efficiency_Status")
        ["Quality_Control_Defect_Rate_%"].mean().reset_index()
    )
    fig_defect = px.bar(
        defect_analysis,
        x="Efficiency_Status",
        y="Quality_Control_Defect_Rate_%",
        color="Efficiency_Status",
        title="Average Defect Rate by Efficiency",
        labels={"Quality_Control_Defect_Rate_%": "Average Defect Rate (%)"}
    )
    right.plotly_chart(fig_defect, width="stretch")

    fig_error = px.histogram(
        filtered_df,
        x="Error_Rate_%",
        nbins=30,
        title="Error Rate Distribution"
    )
    st.plotly_chart(fig_error, width="stretch")

    st.subheader("Machine Production Comparison")
    machine_comparison = (
        filtered_df.groupby("Machine_ID")
        .agg(
            Average_Speed=("Production_Speed_units_per_hr", "mean"),
            Average_Defect=("Quality_Control_Defect_Rate_%", "mean"),
            Average_Error=("Error_Rate_%", "mean")
        )
        .reset_index()
        .sort_values("Average_Speed", ascending=False)
    )
    st.dataframe(machine_comparison, width="stretch")

elif page == "Anomaly Monitoring":
    st.header("Anomaly Monitoring")
    st.caption("Isolation Forest identifies unusual sensor patterns. An anomaly is not proof of machine failure.")

    try:
        anomaly_df = add_anomaly_results(
            filtered_df,
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime
        )
    except Exception as error:
        st.error(f"Anomaly scoring failed: {error}")
        st.stop()

    anomaly_rows = anomaly_df[anomaly_df["Anomaly_Status"] == "Anomaly"]
    normal_rows = anomaly_df[anomaly_df["Anomaly_Status"] == "Normal"]
    unscored_rows = anomaly_df[anomaly_df["Anomaly_Status"] == "Not Scored"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records Scored", f"{len(normal_rows) + len(anomaly_rows):,}")
    c2.metric("Anomalies Detected", f"{len(anomaly_rows):,}")
    c3.metric(
        "Anomaly Rate",
        f"{len(anomaly_rows) / max(len(normal_rows) + len(anomaly_rows), 1) * 100:.2f}%"
    )
    c4.metric("Unscored Records", f"{len(unscored_rows):,}")

    left, right = st.columns(2)

    status_counts = (
        anomaly_df["Anomaly_Status"].value_counts()
        .rename_axis("Status").reset_index(name="Records")
    )
    fig_status = px.pie(
        status_counts,
        names="Status",
        values="Records",
        hole=0.5,
        title="Normal vs Anomalous Records"
    )
    left.plotly_chart(fig_status, width="stretch")

    if not anomaly_rows.empty:
        severity_counts = (
            anomaly_rows["Anomaly_Severity"].value_counts()
            .rename_axis("Severity").reset_index(name="Records")
        )
        fig_severity = px.bar(
            severity_counts,
            x="Severity",
            y="Records",
            color="Severity",
            title="Anomaly Severity Distribution"
        )
        right.plotly_chart(fig_severity, width="stretch")

        machine_anomalies = (
            anomaly_df.groupby("Machine_ID")
            .agg(
                Total_Records=("Anomaly_Status", "size"),
                Anomalies=("Anomaly_Status", lambda values: (values == "Anomaly").sum())
            )
            .reset_index()
        )
        machine_anomalies["Anomaly_Rate_%"] = (
            machine_anomalies["Anomalies"] / machine_anomalies["Total_Records"] * 100
        )
        fig_machine = px.bar(
            machine_anomalies.sort_values("Anomaly_Rate_%", ascending=False),
            x="Machine_ID",
            y="Anomaly_Rate_%",
            title="Anomaly Rate by Machine",
            labels={"Anomaly_Rate_%": "Anomaly Rate (%)"}
        )
        st.plotly_chart(fig_machine, width="stretch")

        machine_filter = st.selectbox(
            "Filter Anomalies by Machine",
            ["All Machines"] + sorted(anomaly_rows["Machine_ID"].dropna().unique().tolist())
        )
        displayed_anomalies = anomaly_rows.copy()
        if machine_filter != "All Machines":
            displayed_anomalies = displayed_anomalies[
                displayed_anomalies["Machine_ID"] == machine_filter
            ]

        st.subheader("Detected Anomaly Records")
        st.dataframe(
            displayed_anomalies.sort_values("Anomaly_Score").head(500),
            width="stretch"
        )

        csv = displayed_anomalies.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Anomaly Records CSV",
            data=csv,
            file_name="factory_anomaly_records.csv",
            mime="text/csv"
        )
    else:
        st.info("No anomalies were detected in the selected date range.")

elif page == "Machine Health":
    st.header("Machine Health Analysis")
    st.caption("Health score is a rule-based operating-condition indicator using provisional project limits. These limits are assumptions for demonstration, not manufacturer specifications or validated failure thresholds.")

    health_df, machine_health = health_analysis(filtered_df)

    average_health = machine_health["Health_Score"].mean()
    healthy_count = (machine_health["Health_Status"] == "Healthy").sum()
    attention_count = (machine_health["Health_Status"] == "Needs Attention").sum()
    critical_count = (machine_health["Health_Status"] == "Critical").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average Health Score", f"{average_health:.1f}/100")
    c2.metric("Healthy Machines", int(healthy_count))
    c3.metric("Needs Attention", int(attention_count))
    c4.metric("Critical Status", int(critical_count))

    st.subheader("Configured Operating Limits")
    limits_table = pd.DataFrame([
        {"Parameter": label, "Lower Limit": lower, "Upper Limit": upper, "Unit": unit}
        for column, (lower, upper, label, unit) in HEALTH_LIMITS.items()
    ])
    st.dataframe(limits_table, width="stretch", hide_index=True)
    st.caption("Edit HEALTH_LIMITS near the top of app.py if you have approved operating limits from the machine manufacturer or project specification.")

    fig_health = px.bar(
        machine_health.sort_values("Health_Score"),
        x="Machine_ID",
        y="Health_Score",
        color="Health_Status",
        title="Rule-Based Machine Operating Score",
        range_y=[0, 100],
        hover_data=[
            "Average_Production_Speed", "Average_Defect_Rate",
            "Average_Error_Rate", "Records"
        ]
    )
    st.plotly_chart(fig_health, width="stretch")

    st.subheader("Machine Health Table")
    machine_health["Recommended Action"] = machine_health.apply(
        recommendation_for_machine, axis=1
    )
    st.dataframe(
        machine_health.sort_values("Health_Score"),
        use_container_width=True
    )

    selected_health_machine = st.selectbox(
        "View Machine Health Details",
        sorted(machine_health["Machine_ID"].dropna().unique())
    )
    selected_row = machine_health[
        machine_health["Machine_ID"] == selected_health_machine
    ].iloc[0]

    st.write(f"**Machine {selected_health_machine}: {selected_row['Health_Status']}**")
    st.progress(int(np.clip(selected_row["Health_Score"], 0, 100)))
    st.write(f"Health score: {selected_row['Health_Score']:.1f}/100")
    st.info(selected_row["Recommended Action"])

    st.download_button(
        "Download Machine Health Report",
        data=machine_health.to_csv(index=False).encode("utf-8"),
        file_name="machine_health_report.csv",
        mime="text/csv"
    )

elif page == "Data Quality":
    st.header("Data Quality Monitoring")

    original_missing = int(df.drop(columns=["DateTime", "Repeated_Timestamp_Flag"], errors="ignore").isna().sum().sum())
    derived_datetime_missing = int(df["DateTime"].isna().sum())
    duplicate_rows = int(df.drop(columns=["DateTime", "Repeated_Timestamp_Flag"], errors="ignore").duplicated().sum())
    repeated_count = int(df["Repeated_Timestamp_Flag"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Missing Source Values", f"{original_missing:,}")
    c3.metric("Invalid DateTime Values", f"{derived_datetime_missing:,}")
    c4.metric("Exact Duplicate Rows", f"{duplicate_rows:,}")

    st.caption(f"Repeated Machine + DateTime records flagged for review: {repeated_count:,}")
    st.divider()

    missing_data = df.drop(
        columns=["DateTime", "Repeated_Timestamp_Flag"], errors="ignore"
    ).isna().sum().reset_index()
    missing_data.columns = ["Column", "Missing Values"]
    missing_data = missing_data.sort_values("Missing Values", ascending=False)

    left, right = st.columns(2)
    left.subheader("Missing Values by Source Column")
    left.dataframe(missing_data, use_container_width=True)

    right.subheader("Timestamp Audit")
    audit_summary = pd.DataFrame({
        "Audit Check": [
            "Invalid or unparsed DateTime",
            "Repeated Machine + DateTime records",
            "Exact duplicate source rows"
        ],
        "Count": [
            derived_datetime_missing,
            repeated_count,
            duplicate_rows
        ]
    })
    right.dataframe(audit_summary, use_container_width=True)

    if repeated_count:
        st.warning(
            f"{repeated_count:,} records share a Machine_ID and DateTime key. "
            "They are flagged for review and have not been automatically deleted."
        )
    else:
        st.success("No repeated Machine_ID + DateTime records were found.")

    if derived_datetime_missing:
        st.warning(
            "Some timestamps could not be parsed. Check the Date and Timestamp formats in the source CSV."
        )

    with st.expander("View Complete Dataset Preview"):
        st.dataframe(df.head(200), width="stretch")

st.divider()
st.caption("Smart Factory Monitoring & Analytics | AI Engineering Project | 2026")
