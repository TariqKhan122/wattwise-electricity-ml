
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# WATTWISE - ELECTRICITY INTELLIGENCE DASHBOARD
# ============================================================

st.set_page_config(
    page_title="WattWise | Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "electricity_ml_models.joblib"

COLORS = {
    "background": "#0B1120",
    "surface": "#111C2F",
    "blue": "#38BDF8",
    "teal": "#2DD4BF",
    "purple": "#A78BFA",
    "orange": "#FBBF24",
    "red": "#FB7185",
    "text": "#E2E8F0",
    "muted": "#94A3B8"
}

# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(56,189,248,0.09), transparent 25%),
        radial-gradient(circle at 5% 30%, rgba(45,212,191,0.06), transparent 25%),
        #0B1120;
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background: #0F192A;
    border-right: 1px solid rgba(148,163,184,0.13);
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -1.2px;
    color: #F8FAFC;
    margin-bottom: 2px;
}

.subtitle {
    color: #94A3B8;
    font-size: 14px;
    margin-bottom: 24px;
}

.eyebrow {
    color: #38BDF8;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    color: #F1F5F9;
    margin-top: 15px;
    margin-bottom: 12px;
}

.kpi-card {
    background: linear-gradient(145deg, #16243A, #111C2F);
    border: 1px solid rgba(148,163,184,0.14);
    border-radius: 15px;
    padding: 19px;
    min-height: 120px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

.kpi-label {
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 11px;
}

.kpi-value {
    color: #F8FAFC;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.8px;
}

.kpi-note {
    color: #64748B;
    font-size: 11px;
    margin-top: 7px;
}

.panel {
    background: #111C2F;
    border: 1px solid rgba(148,163,184,0.13);
    border-radius: 15px;
    padding: 18px;
}

.status-pill {
    display: inline-block;
    background: rgba(45,212,191,0.12);
    color: #2DD4BF;
    border: 1px solid rgba(45,212,191,0.25);
    padding: 5px 10px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
}

.info-box {
    background: rgba(56,189,248,0.07);
    border-left: 3px solid #38BDF8;
    border-radius: 8px;
    padding: 13px 16px;
    color: #CBD5E1;
    font-size: 13px;
}

hr {
    border-color: rgba(148,163,184,0.13);
}

div[data-testid="stMetric"] {
    background: #111C2F;
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 12px;
    padding: 14px;
}

/* Clearer tab labels and active state */
.stTabs [data-baseweb="tab"] {
    color: #CBD5E1 !important;
    font-weight: 650;
    font-size: 14px;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC !important;
}
.stTabs [aria-selected="true"] {
    color: #38BDF8 !important;
    border-bottom-color: #38BDF8 !important;
}

/* Buttons and upload controls */
.stButton button, .stDownloadButton button {
    background: linear-gradient(90deg, #0284C7, #0D9488);
    color: #FFFFFF !important;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
}
.stButton button:hover, .stDownloadButton button:hover {
    border: 1px solid #67E8F9;
    color: #FFFFFF !important;
}
[data-testid="stFileUploader"] section {
    background: #142238;
    border: 1px dashed #64748B;
    border-radius: 10px;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] label,
[data-testid="stSlider"] label,
[data-testid="stSelectbox"] label {
    color: #E2E8F0 !important;
}
[data-testid="stFileUploader"] button {
    color: #F8FAFC !important;
    border-color: #64748B !important;
}
.stCaption, [data-testid="stCaptionContainer"] {
    color: #AFC0D4 !important;
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 10px;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #F1F5F9 !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL BUNDLE
# ============================================================

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


try:
    bundle = load_bundle()
except Exception as error:
    st.error(f"Could not load the model bundle: {error}")
    st.stop()


forecast_models = bundle["forecast_models"]
anomaly_model = bundle["anomaly_model"]
forecast_features = bundle["forecast_features"]
anomaly_features = bundle["anomaly_features"]

building_id = bundle.get("building_id", "Unknown Building")
forecast_metrics = bundle.get("forecast_metrics", pd.DataFrame())
overall_metrics = bundle.get("overall_metrics", {})

thresholds = bundle.get("anomaly_thresholds", {})
lower_bound = thresholds.get("lower_bound", np.nan)
upper_bound = thresholds.get("upper_bound", np.nan)


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_history(df):
    """Prepare hourly consumption data and ML features."""

    df = df.copy()

    if "timestamp" not in df.columns or "consumption_kwh" not in df.columns:
        raise ValueError(
            "CSV must contain timestamp and consumption_kwh columns."
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )
    df["consumption_kwh"] = pd.to_numeric(
        df["consumption_kwh"], errors="coerce"
    )

    df = df.dropna(
        subset=["timestamp", "consumption_kwh"]
    ).sort_values("timestamp")

    df = df.drop_duplicates(
        subset=["timestamp"], keep="last"
    ).reset_index(drop=True)

    if len(df) < 169:
        raise ValueError(
            "At least 169 hourly records are required for forecasting."
        )

    # Lag features require consecutive hourly observations.
    time_steps = df["timestamp"].diff().dropna()
    if not time_steps.eq(pd.Timedelta(hours=1)).all():
        bad_steps = int((~time_steps.eq(pd.Timedelta(hours=1))).sum())
        raise ValueError(
            f"Your data contains {bad_steps} timestamp gaps or irregular intervals. "
            "Please provide continuous hourly readings before forecasting."
        )

    if (df["consumption_kwh"] < 0).any():
        raise ValueError(
            "Negative consumption values were found. Please verify the readings "
            "or confirm that this is a net-energy dataset."
        )

    df["current_consumption"] = df["consumption_kwh"]
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["day_of_month"] = df["timestamp"].dt.day
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["lag_1"] = df["consumption_kwh"].shift(1)
    df["lag_24"] = df["consumption_kwh"].shift(24)
    df["lag_168"] = df["consumption_kwh"].shift(168)

    shifted = df["consumption_kwh"].shift(1)

    df["rolling_mean_24"] = shifted.rolling(24).mean()
    df["rolling_mean_168"] = shifted.rolling(168).mean()

    return df


try:
    history = bundle["history"].copy()
    history["timestamp"] = pd.to_datetime(history["timestamp"])
    history = history.sort_values("timestamp").reset_index(drop=True)

    # Recalculate features if they are missing.
    required_columns = set(
        forecast_features + anomaly_features
    )

    if not required_columns.issubset(history.columns):
        history = prepare_history(history)

except Exception as error:
    st.error(f"Could not prepare historical data: {error}")
    st.stop()


# ============================================================
# OPTIONAL CSV UPLOAD
# ============================================================

st.sidebar.markdown("## ⚡ WattWise")
st.sidebar.caption("Electricity Intelligence Platform")
st.sidebar.divider()

st.sidebar.markdown("### Data Source")

uploaded_file = st.sidebar.file_uploader(
    "Upload newer hourly consumption data",
    type=["csv"],
    help="Required columns: timestamp, consumption_kwh"
)

if uploaded_file is not None:
    try:
        uploaded_df = pd.read_csv(uploaded_file)
        active_history = prepare_history(uploaded_df)
        st.sidebar.success(
            f"Uploaded {len(active_history):,} continuous hourly records."
        )
    except Exception as error:
        st.sidebar.error(str(error))
        active_history = history
else:
    active_history = history

latest = active_history.iloc[-1]
latest_timestamp = latest["timestamp"]
latest_consumption = float(latest["consumption_kwh"])

st.sidebar.divider()
st.sidebar.markdown("### Project Information")
st.sidebar.caption(f"Building: {building_id}")
st.sidebar.caption(f"Forecasting models: {len(forecast_models)}")
st.sidebar.caption("Algorithms: HistGradientBoosting")
st.sidebar.caption("Anomaly detection: Isolation Forest + IQR")

st.sidebar.markdown(
    '<span class="status-pill">● Model bundle loaded</span>',
    unsafe_allow_html=True
)


# ============================================================
# FORECAST GENERATION
# ============================================================

def get_model(horizon):
    if horizon in forecast_models:
        return forecast_models[horizon]
    return forecast_models[str(horizon)]


def generate_forecast(df, bundle, number_of_hours=24):
    """Generate direct multi-horizon predictions."""

    origin = df.iloc[-1]
    predictions = []

    for horizon in range(1, number_of_hours + 1):

        future_timestamp = (
            origin["timestamp"] + pd.Timedelta(hours=horizon)
        )

        features = {
            "current_consumption": float(
                origin["consumption_kwh"]
            ),
            "lag_1": float(origin["lag_1"]),
            "lag_24": float(origin["lag_24"]),
            "lag_168": float(origin["lag_168"]),
            "rolling_mean_24": float(origin["rolling_mean_24"]),
            "rolling_mean_168": float(origin["rolling_mean_168"]),
            "future_hour": future_timestamp.hour,
            "future_day_of_week": future_timestamp.dayofweek,
            "future_month": future_timestamp.month,
            "future_day_of_month": future_timestamp.day,
            "future_is_weekend": int(
                future_timestamp.dayofweek >= 5
            )
        }

        X = pd.DataFrame(
            [features],
            columns=bundle["forecast_features"]
        )

        prediction = float(
            get_model(horizon).predict(X)[0]
        )

        predictions.append({
            "timestamp": future_timestamp,
            "horizon": horizon,
            "predicted_consumption": max(0, prediction)
        })

    return pd.DataFrame(predictions)


forecast = None
forecast_error = None

try:
    forecast = generate_forecast(
        active_history, bundle, 24
    )
except Exception as error:
    forecast_error = str(error)


# ============================================================
# ANOMALY DETECTION
# ============================================================

def detect_anomalies(df):
    result = df.dropna(
        subset=anomaly_features
    ).copy()

    X = result[anomaly_features]

    result["if_prediction"] = anomaly_model.predict(X)
    result["if_anomaly"] = (
        result["if_prediction"] == -1
    )

    if pd.notna(lower_bound) and pd.notna(upper_bound):
        result["iqr_anomaly"] = (
            (result["consumption_kwh"] < lower_bound) |
            (result["consumption_kwh"] > upper_bound)
        )
    else:
        result["iqr_anomaly"] = False

    result["anomaly"] = (
        result["if_anomaly"] | result["iqr_anomaly"]
    )

    result["anomaly_type"] = np.select(
        [
            result["if_anomaly"] & result["iqr_anomaly"],
            result["if_anomaly"],
            result["iqr_anomaly"]
        ],
        [
            "Both methods",
            "Isolation Forest",
            "IQR threshold"
        ],
        default="Normal"
    )

    return result


try:
    anomaly_data = detect_anomalies(active_history)
    anomaly_count = int(anomaly_data["anomaly"].sum())
except Exception as error:
    anomaly_data = pd.DataFrame()
    anomaly_count = 0
    st.warning(f"Anomaly analysis unavailable: {error}")


# ============================================================
# CHART HELPERS
# ============================================================

def chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#E2E8F0",
            family="DM Sans",
            size=12
        ),
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#CBD5E1", size=11),
            title_font=dict(color="#E2E8F0", size=12),
            linecolor="rgba(148,163,184,0.35)"
        ),
        yaxis=dict(
            gridcolor="rgba(148,163,184,0.18)",
            zeroline=False,
            tickfont=dict(color="#CBD5E1", size=11),
            title_font=dict(color="#E2E8F0", size=12),
            linecolor="rgba(148,163,184,0.35)"
        )
    )
    return fig


def kpi(label, value, note):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="eyebrow">ENERGY ANALYTICS • MACHINE LEARNING</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">WattWise <span style="color:#38BDF8">⚡</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Electricity Consumption Forecasting & Anomaly Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <div class="info-box">
        <b>Monitoring:</b> {building_id}
        &nbsp; | &nbsp;
        <b>Latest available reading:</b> {latest_timestamp:%d %b %Y, %H:%M}
        &nbsp; | &nbsp;
        <b>Data records:</b> {len(active_history):,}
    </div>
    """,
    unsafe_allow_html=True
)

if uploaded_file is None:
    st.caption(
        "Historical demonstration mode: the original BDG2 dataset ends in December 2017. "
        "Upload newer hourly readings from the sidebar to generate forecasts from newer data."
    )
else:
    st.caption(
        "Using uploaded data. Predictions are model-based estimates; "
        "performance on newer data may differ from historical test performance."
    )

st.write("")


# ============================================================
# NAVIGATION
# ============================================================

overview_tab, forecast_tab, anomaly_tab, performance_tab, error_tab, dataset_tab = st.tabs([
    "◈  Overview",
    "⌁  Forecast",
    "⚠  Anomalies",
    "▥  Model Performance",
    "⌘  Error Analysis",
    "▤  Dataset Explorer"
])


# ============================================================
# OVERVIEW
# ============================================================

with overview_tab:

    st.markdown(
        '<div class="section-title">Building at a glance</div>',
        unsafe_allow_html=True
    )

    average_consumption = active_history[
        "consumption_kwh"
    ].mean()

    max_consumption = active_history[
        "consumption_kwh"
    ].max()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        kpi(
            "LATEST CONSUMPTION",
            f"{latest_consumption:,.1f} kWh",
            "Most recent available reading"
        )

    with col2:
        kpi(
            "AVERAGE CONSUMPTION",
            f"{average_consumption:,.1f} kWh",
            "Average hourly consumption"
        )

    with col3:
        kpi(
            "PEAK CONSUMPTION",
            f"{max_consumption:,.1f} kWh",
            "Highest recorded hourly value"
        )

    with col4:
        kpi(
            "FLAGGED OBSERVATIONS",
            f"{anomaly_count:,}",
            "Combined Isolation Forest and IQR flags"
        )

    st.write("")

    left, right = st.columns([1.7, 1])

    with left:
        st.markdown(
            '<div class="section-title">Electricity consumption trend</div>',
            unsafe_allow_html=True
        )

        recent = active_history.tail(336)

        fig = px.area(
            recent,
            x="timestamp",
            y="consumption_kwh"
        )

        fig.update_traces(
            line_color=COLORS["blue"],
            fillcolor="rgba(56,189,248,0.12)"
        )

        fig.update_yaxes(title="Consumption (kWh)")
        fig.update_xaxes(title="")

        st.plotly_chart(
            chart_layout(fig, 380),
            use_container_width=True
        )

    with right:
        st.markdown(
            '<div class="section-title">Consumption by weekday</div>',
            unsafe_allow_html=True
        )

        weekday = (
            active_history
            .groupby("day_of_week")["consumption_kwh"]
            .mean()
            .reindex(range(7))
            .reset_index()
        )

        weekday_names = [
            "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
        ]

        weekday["day"] = weekday["day_of_week"].map(
            dict(enumerate(weekday_names))
        )

        fig = px.bar(
            weekday,
            x="day",
            y="consumption_kwh"
        )

        fig.update_traces(
            marker_color=COLORS["teal"],
            marker_line_width=0
        )

        fig.update_yaxes(title="Average kWh")
        fig.update_xaxes(title="")

        st.plotly_chart(
            chart_layout(fig, 380),
            use_container_width=True
        )

    st.markdown(
        '<div class="section-title">Upcoming forecast snapshot</div>',
        unsafe_allow_html=True
    )

    if forecast is not None:
        c1, c2, c3 = st.columns(3)

        with c1:
            kpi(
                "NEXT HOUR",
                f"{forecast.iloc[0]['predicted_consumption']:,.1f} kWh",
                str(forecast.iloc[0]["timestamp"])
            )

        with c2:
            kpi(
                "NEXT 24H AVERAGE",
                f"{forecast['predicted_consumption'].mean():,.1f} kWh",
                "Average predicted hourly consumption"
            )

        with c3:
            peak_row = forecast.loc[
                forecast["predicted_consumption"].idxmax()
            ]

            kpi(
                "FORECAST PEAK",
                f"{peak_row['predicted_consumption']:,.1f} kWh",
                peak_row["timestamp"].strftime("%d %b, %H:%M")
            )
    else:
        st.warning(f"Forecast unavailable: {forecast_error}")


# ============================================================
# FORECAST
# ============================================================

with forecast_tab:

    st.markdown(
        '<div class="section-title">24-hour electricity forecast</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Each forecast horizon is predicted by its own trained "
        "HistGradientBoosting model."
    )

    if forecast is not None:

        number_of_hours = st.slider(
            "Select forecast horizon",
            min_value=1,
            max_value=24,
            value=24
        )

        selected_forecast = forecast.head(number_of_hours)

        f1, f2, f3 = st.columns(3)

        with f1:
            kpi(
                "PREDICTED TOTAL",
                f"{selected_forecast['predicted_consumption'].sum():,.1f} kWh",
                f"Next {number_of_hours} hours"
            )

        with f2:
            kpi(
                "AVERAGE FORECAST",
                f"{selected_forecast['predicted_consumption'].mean():,.1f} kWh",
                "Predicted hourly average"
            )

        with f3:
            kpi(
                "MAXIMUM FORECAST",
                f"{selected_forecast['predicted_consumption'].max():,.1f} kWh",
                "Highest predicted hour"
            )

        st.write("")

        fig = go.Figure()

        recent = active_history.tail(48)

        fig.add_trace(go.Scatter(
            x=recent["timestamp"],
            y=recent["consumption_kwh"],
            name="Historical",
            mode="lines",
            line=dict(color=COLORS["blue"], width=2)
        ))

        fig.add_trace(go.Scatter(
            x=selected_forecast["timestamp"],
            y=selected_forecast["predicted_consumption"],
            name="Forecast",
            mode="lines+markers",
            line=dict(color=COLORS["teal"], width=3, dash="dot"),
            marker=dict(size=6)
        ))

        fig.update_layout(
            title="Historical vs predicted consumption",
            xaxis_title="Time",
            yaxis_title="Consumption (kWh)"
        )

        st.plotly_chart(
            chart_layout(fig, 430),
            use_container_width=True
        )

        st.markdown("#### Forecast details")

        display_forecast = selected_forecast.copy()
        display_forecast["timestamp"] = (
            display_forecast["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        )
        display_forecast["predicted_consumption"] = (
            display_forecast["predicted_consumption"].round(2)
        )

        display_forecast.columns = [
            "Timestamp",
            "Forecast Hour",
            "Predicted Consumption (kWh)"
        ]

        st.dataframe(
            display_forecast,
            use_container_width=True,
            hide_index=True
        )

        csv = selected_forecast.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download forecast CSV",
            data=csv,
            file_name="wattwise_24_hour_forecast.csv",
            mime="text/csv"
        )

    else:
        st.error(f"Forecast generation failed: {forecast_error}")


# ============================================================
# ANOMALY DETECTION
# ============================================================

with anomaly_tab:

    st.markdown(
        '<div class="section-title">Consumption anomaly intelligence</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unusual consumption observations are flagged using "
        "Isolation Forest and an IQR statistical threshold."
    )

    if not anomaly_data.empty:

        flagged = anomaly_data[
            anomaly_data["anomaly"]
        ].copy()

        total_scored = len(anomaly_data)
        flagged_count = len(flagged)
        flag_rate = (100 * flagged_count / total_scored) if total_scored else 0
        both_count = int(
            (anomaly_data["if_anomaly"] & anomaly_data["iqr_anomaly"]).sum()
        )
        if_only_count = int(
            (anomaly_data["if_anomaly"] & ~anomaly_data["iqr_anomaly"]).sum()
        )
        iqr_only_count = int(
            (~anomaly_data["if_anomaly"] & anomaly_data["iqr_anomaly"]).sum()
        )

        a1, a2, a3, a4 = st.columns(4)

        with a1:
            kpi(
                "FLAGGED OBSERVATIONS",
                f"{flagged_count:,}",
                f"{flag_rate:.1f}% of {total_scored:,} scored records"
            )

        with a2:
            kpi(
                "ISOLATION FOREST",
                f"{int(anomaly_data['if_anomaly'].sum()):,}",
                "Model-based flags"
            )

        with a3:
            kpi(
                "IQR FLAGS",
                f"{int(anomaly_data['iqr_anomaly'].sum()):,}",
                "Statistical threshold flags"
            )

        with a4:
            kpi(
                "BOTH METHODS",
                f"{both_count:,}",
                "Flagged by both methods"
            )

        st.caption(
            f"Breakdown: {if_only_count:,} Isolation Forest only · "
            f"{iqr_only_count:,} IQR only · {both_count:,} both methods. "
            "Counts cover all currently loaded records, not just the held-out test period."
        )

        if flag_rate > 10:
            st.warning(
                "A relatively high share of observations is flagged. "
                "Treat these as review candidates, not confirmed faults. "
                "Review score distributions and building operating patterns."
            )

        st.write("")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=anomaly_data["timestamp"],
            y=anomaly_data["consumption_kwh"],
            mode="lines",
            name="Consumption",
            line=dict(color=COLORS["blue"], width=1.5)
        ))

        fig.add_trace(go.Scatter(
            x=flagged["timestamp"],
            y=flagged["consumption_kwh"],
            mode="markers",
            name="Flagged observations",
            marker=dict(
                color=COLORS["red"],
                size=7,
                symbol="x"
            )
        ))

        fig.update_layout(
            title="Detected unusual consumption",
            xaxis_title="Time",
            yaxis_title="Consumption (kWh)"
        )

        st.plotly_chart(
            chart_layout(fig, 400),
            use_container_width=True
        )

        st.markdown("#### Detection methods")

        m1, m2 = st.columns(2)

        with m1:
            st.markdown("**Isolation Forest**")
            st.write(
                "An unsupervised machine learning algorithm that "
                "identifies observations that are easier to isolate."
            )

        with m2:
            st.markdown("**IQR statistical threshold**")
            st.write(
                "Flags observations outside the saved lower and "
                "upper interquartile-range thresholds."
            )

        st.markdown("#### Flagged observations")

        if not flagged.empty:
            display_anomalies = flagged[
                [
                    "timestamp",
                    "consumption_kwh",
                    "anomaly_type"
                ]
            ].copy()

            display_anomalies["timestamp"] = (
                display_anomalies["timestamp"].astype(str)
            )

            display_anomalies.columns = [
                "Timestamp",
                "Consumption (kWh)",
                "Detection Method"
            ]

            st.dataframe(
                display_anomalies.sort_values(
                    "Consumption (kWh)", ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download anomaly report",
                data=display_anomalies.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="wattwise_anomaly_report.csv",
                mime="text/csv"
            )
        else:
            st.success("No anomalies were flagged.")

        st.caption(
            "An anomaly is an unusual observation, not proof of a fault "
            "or a specific cause. No verified ground-truth anomaly labels "
            "are available. The Isolation Forest was trained on the training "
            "split; this dashboard scores all available records, so these totals "
            "are descriptive flags, not test-set classification metrics."
        )

    else:
        st.warning("No anomaly results are available.")


# ============================================================
# MODEL PERFORMANCE
# ============================================================

with performance_tab:

    st.markdown(
        '<div class="section-title">Forecast model performance</div>',
        unsafe_allow_html=True
    )

    st.write(
        "The following results come from the chronological test evaluation "
        "of the 24 direct forecasting models."
    )

    if isinstance(forecast_metrics, pd.DataFrame) and not forecast_metrics.empty:

        metrics = forecast_metrics.copy()
        metrics.columns = [str(column).strip() for column in metrics.columns]

        horizon_column = next(
            (column for column in metrics.columns
             if column.lower() in {"horizon", "forecast_horizon"}),
            None
        )
        if horizon_column and horizon_column != "Horizon":
            metrics = metrics.rename(columns={horizon_column: "Horizon"})

        if "Horizon" in metrics.columns:
            metrics["Horizon"] = pd.to_numeric(
                metrics["Horizon"], errors="coerce"
            )
            metrics = metrics.dropna(subset=["Horizon"]).sort_values("Horizon")

        st.markdown("#### Performance across forecast horizons")

        metric_options = [
            c for c in [
                "Test_MAE",
                "Test_RMSE",
                "Test_sMAPE",
                "Test_R2"
            ] if c in metrics.columns
        ]

        if metric_options:
            selected_metric = st.selectbox(
                "Choose evaluation metric",
                metric_options,
                index=0
            )

            fig = px.line(
                metrics,
                x="Horizon",
                y=selected_metric,
                markers=True
            )

            fig.update_traces(
                line_color=COLORS["blue"],
                marker_color=COLORS["teal"],
                line_width=3
            )

            fig.update_layout(
                title=f"{selected_metric} by forecast horizon",
                xaxis_title="Forecast horizon (hours)",
                yaxis_title=selected_metric
            )

            st.plotly_chart(
                chart_layout(fig, 380),
                use_container_width=True
            )

        st.markdown("#### Detailed horizon metrics")

        st.dataframe(
            metrics.round(3),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download model metrics",
            data=metrics.to_csv(index=False).encode("utf-8"),
            file_name="wattwise_model_metrics.csv",
            mime="text/csv"
        )

        if overall_metrics:
            st.markdown("#### Average forecast metrics")

            x1, x2, x3 = st.columns(3)

            with x1:
                kpi(
                    "AVERAGE MAE",
                    f"{overall_metrics.get('MAE', 0):,.2f}",
                    "Across 24 horizons"
                )

            with x2:
                kpi(
                    "AVERAGE RMSE",
                    f"{overall_metrics.get('RMSE', 0):,.2f}",
                    "Across 24 horizons"
                )

            with x3:
                kpi(
                    "AVERAGE sMAPE",
                    f"{overall_metrics.get('sMAPE', 0):,.2f}%",
                    "Across 24 horizons"
                )

    else:
        st.warning("Forecast evaluation metrics are unavailable.")

    st.markdown("#### Model information")

    st.write(
        "**Forecasting algorithm:** HistGradientBoostingRegressor"
    )
    st.write(
        "**Forecasting architecture:** 24 separate direct forecasting models"
    )
    st.write(
        "**Anomaly detection:** Isolation Forest"
    )
    st.write(
        "**Validation approach:** Chronological time-series validation"
    )
    st.write(
        "**Hyperparameter tuning:** RandomizedSearchCV with TimeSeriesSplit"
    )


# ============================================================
# ERROR ANALYSIS
# ============================================================

with error_tab:

    st.markdown(
        '<div class="section-title">Prediction error analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze how far the one-hour predictions were from actual "
        "electricity consumption."
    )

    error_path = BASE_DIR / "one_hour_prediction_errors.csv"

    if error_path.exists():

        errors = pd.read_csv(error_path)

        st.markdown("#### Error dataset")

        st.caption(
            "The original error-analysis file is loaded from your project folder."
        )

        numeric_cols = errors.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_cols:
            st.dataframe(
                errors.head(100),
                use_container_width=True,
                hide_index=True
            )

            residual_col = next(
                (
                    c for c in errors.columns
                    if any(term in c.lower() for term in
                           ("residual", "prediction_error", "forecast_error", "error"))
                ),
                None
            )

            if residual_col:
                residuals = pd.to_numeric(
                    errors[residual_col],
                    errors="coerce"
                ).dropna()

                e1, e2, e3 = st.columns(3)

                with e1:
                    kpi(
                        "MEAN RESIDUAL",
                        f"{residuals.mean():,.2f}",
                        "Average signed error"
                    )

                with e2:
                    kpi(
                        "MEDIAN RESIDUAL",
                        f"{residuals.median():,.2f}",
                        "Middle signed error"
                    )

                with e3:
                    kpi(
                        "95TH PERCENTILE ABS ERROR",
                        f"{np.percentile(np.abs(residuals), 95):,.2f}",
                        "Absolute residual"
                    )

                fig = px.histogram(
                    x=residuals,
                    nbins=50,
                    labels={"x": "Residual (kWh)"}
                )

                fig.update_traces(
                    marker_color=COLORS["purple"]
                )

                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color=COLORS["teal"]
                )

                fig.update_layout(
                    title="Residual distribution",
                    yaxis_title="Frequency"
                )

                st.plotly_chart(
                    chart_layout(fig, 350),
                    use_container_width=True
                )

        else:
            st.info("No numeric error columns were found.")

    else:
        st.info(
            "one_hour_prediction_errors.csv was not found. "
            "Place the saved error-analysis CSV in the project folder."
        )

    error_analysis_path = BASE_DIR / "error_analysis.csv"

    if error_analysis_path.exists():
        st.markdown("#### Additional error analysis")
        extra_errors = pd.read_csv(error_analysis_path)
        st.dataframe(
            extra_errors.head(100),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# DATASET EXPLORER
# ============================================================

with dataset_tab:

    st.markdown(
        '<div class="section-title">Historical dataset explorer</div>',
        unsafe_allow_html=True
    )

    d1, d2, d3 = st.columns(3)

    with d1:
        kpi(
            "TOTAL RECORDS",
            f"{len(active_history):,}",
            "Hourly observations"
        )

    with d2:
        kpi(
            "DATA START",
            active_history["timestamp"].min().strftime("%d %b %Y"),
            "First available reading"
        )

    with d3:
        kpi(
            "DATA END",
            active_history["timestamp"].max().strftime("%d %b %Y"),
            "Last available reading"
        )

    st.write("")

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            active_history,
            x="consumption_kwh",
            nbins=45
        )

        fig.update_traces(
            marker_color=COLORS["blue"]
        )

        fig.update_layout(
            title="Consumption distribution",
            xaxis_title="Consumption (kWh)",
            yaxis_title="Frequency"
        )

        st.plotly_chart(
            chart_layout(fig, 350),
            use_container_width=True
        )

    with right:
        monthly = (
            active_history
            .set_index("timestamp")["consumption_kwh"]
            .resample("ME")
            .mean()
            .reset_index()
        )

        fig = px.line(
            monthly,
            x="timestamp",
            y="consumption_kwh",
            markers=True
        )

        fig.update_traces(
            line_color=COLORS["teal"]
        )

        fig.update_layout(
            title="Monthly average consumption",
            xaxis_title="Month",
            yaxis_title="Average kWh"
        )

        st.plotly_chart(
            chart_layout(fig, 350),
            use_container_width=True
        )

    st.markdown("#### Descriptive statistics")

    stats = active_history[
        "consumption_kwh"
    ].describe().to_frame("Consumption (kWh)")

    st.dataframe(
        stats.round(3),
        use_container_width=True
    )

    st.markdown("#### Historical data preview")

    st.dataframe(
        active_history.tail(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download active dataset",
        data=active_history.to_csv(index=False).encode("utf-8"),
        file_name="wattwise_active_dataset.csv",
        mime="text/csv"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px 0 25px 0;">
        <div style="font-size:17px;font-weight:800;color:#E2E8F0;">
            WATTWISE <span style="color:#38BDF8">⚡</span>
        </div>
        <div style="font-size:11px;color:#64748B;margin-top:6px;">
            Electricity Consumption Forecasting & Anomaly Detection
            <br>
            Built with Python • Scikit-learn • Streamlit • Plotly
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

