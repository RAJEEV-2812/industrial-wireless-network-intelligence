
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Industrial Wireless Network Intelligence",
    page_icon="📡",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "experiments"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# ==========================================
# 2. DATA LOADING
# ==========================================

@st.cache_data
def load_experiments():
    files = sorted(RAW.glob("*.csv"))

    if not files:
        return pd.DataFrame()

    df = pd.concat(
        [pd.read_csv(f) for f in files],
        ignore_index=True
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    return df.sort_values(
        ["experiment_id", "sample_id"]
    )


def show_csv(path):
    if path.exists():
        st.dataframe(
            pd.read_csv(path),
            use_container_width=True
        )
    else:
        st.info(f"Result not available: {path.name}")


def show_image(filename):
    path = RESULTS / filename

    if path.exists():
        st.image(str(path), use_container_width=True)


df = load_experiments()

if df.empty:
    st.error("No experimental datasets found.")
    st.stop()

# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("📡 Network Intelligence")

st.sidebar.markdown(
    "Industrial Wireless Network Analysis"
)

conditions = sorted(
    df["condition"].unique()
)

selected = st.sidebar.multiselect(
    "Network conditions",
    conditions,
    default=conditions
)

filtered = df[
    df["condition"].isin(selected)
].copy()

if filtered.empty:
    st.warning("Select at least one network condition.")
    st.stop()

experiment_ids = sorted(
    filtered["experiment_id"].unique()
)

selected_experiment = st.sidebar.selectbox(
    "Experiment for time-series analysis",
    experiment_ids
)

run = filtered[
    filtered["experiment_id"] == selected_experiment
].copy()

if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()

st.sidebar.markdown("""
### AI Models

- Isolation Forest
- LSTM
- Autoencoder

### Technologies

- Python
- PyTorch
- Scikit-learn
- Plotly
- Streamlit
- ICMP / TCP-IP
""")

# ==========================================
# 4. HEADER
# ==========================================

st.title(
    "📡 Industrial Wireless Network Intelligence"
)

st.markdown(
    "AI-powered anomaly detection and network "
    "performance prediction"
)

st.caption(
    "Research prototype | Recorded network experiments"
)

# ==========================================
# 5. NETWORK METRICS
# ==========================================

gateway_mean = filtered["gateway_rtt_ms"].mean()
internet_mean = filtered["internet_rtt_ms"].mean()

gateway_loss = (
    1 - filtered["gateway_received"].mean()
) * 100

internet_loss = (
    1 - filtered["internet_received"].mean()
) * 100

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Gateway RTT",
    f"{gateway_mean:.2f} ms"
)

c2.metric(
    "Internet RTT",
    f"{internet_mean:.2f} ms"
)

c3.metric(
    "Gateway Probe Loss",
    f"{gateway_loss:.2f}%"
)

c4.metric(
    "Internet Probe Loss",
    f"{internet_loss:.2f}%"
)

c5.metric(
    "Measurements",
    len(filtered)
)

st.divider()

# ==========================================
# 6. DASHBOARD TABS
# ==========================================

tabs = st.tabs([
    "Network Overview",
    "Isolation Forest",
    "LSTM Prediction",
    "Autoencoder",
    "Model Evaluation",
    "About Project"
])

# ==========================================
# 7. NETWORK OVERVIEW
# ==========================================

with tabs[0]:

    st.subheader("Network Latency Monitoring")

    st.caption(
        f"Experiment: {selected_experiment} | "
        f"Condition: {run['condition'].iloc[0]}"
    )

    fig = px.line(
        run,
        x="sample_id",
        y=[
            "gateway_rtt_ms",
            "internet_rtt_ms"
        ],
        labels={
            "sample_id": "Sample",
            "value": "Round-trip time (ms)",
            "variable": "Network target"
        },
        title="Gateway and Internet Latency"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.box(
            filtered,
            x="condition",
            y="internet_rtt_ms",
            color="condition",
            title="Latency Distribution by Condition"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with right:

        loss = filtered.groupby("condition")[
            ["gateway_received", "internet_received"]
        ].mean()

        loss = (1 - loss) * 100

        loss.columns = [
            "Gateway loss",
            "Internet loss"
        ]

        fig = px.bar(
            loss.reset_index(),
            x="condition",
            y=["Gateway loss", "Internet loss"],
            barmode="group",
            labels={"value": "Probe loss (%)"},
            title="Probe Loss by Condition"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.subheader("Experimental Measurements")

    st.dataframe(
        filtered,
        use_container_width=True
    )

    st.download_button(
        "Download selected measurements",
        filtered.to_csv(index=False),
        file_name="network_measurements.csv",
        mime="text/csv"
    )

# ==========================================
# 8. ISOLATION FOREST
# ==========================================

with tabs[1]:

    st.subheader("Isolation Forest Anomaly Detection")

    st.markdown(
        "Unsupervised machine learning for identifying "
        "unusual network behavior."
    )

    st.markdown("#### Independent evaluation")

    show_csv(
        RESULTS / "evaluation_by_condition.csv"
    )

    show_image(
        "detection_rate_comparison.png"
    )

    st.markdown("#### Original experiment results")

    show_csv(
        RESULTS / "anomaly_summary.csv"
    )

# ==========================================
# 9. LSTM PREDICTION
# ==========================================

with tabs[2]:

    st.subheader("LSTM Network Latency Prediction")

    st.markdown(
        "Time-series forecasting using a Long "
        "Short-Term Memory neural network."
    )

    show_csv(
        RESULTS / "lstm_metrics.csv"
    )

    left, right = st.columns(2)

    with left:
        show_image(
            "lstm_training_loss.png"
        )

    with right:
        show_image(
            "lstm_model_comparison.png"
        )

    show_image(
        "lstm_latency_prediction.png"
    )

    show_image(
        "lstm_error_distribution.png"
    )

    with st.expander("View prediction dataset"):
        show_csv(
            PROCESSED / "lstm_predictions.csv"
        )

# ==========================================
# 10. AUTOENCODER
# ==========================================

with tabs[3]:

    st.subheader("Autoencoder Anomaly Detection")

    st.markdown(
        "Deep learning-based anomaly detection "
        "using reconstruction errors."
    )

    show_csv(
        RESULTS / "autoencoder_summary.csv"
    )

    left, right = st.columns(2)

    with left:
        show_image(
            "autoencoder_training_loss.png"
        )

    with right:
        show_image(
            "autoencoder_anomaly_rates.png"
        )

    show_image(
        "autoencoder_reconstruction_error.png"
    )

    with st.expander("View prediction dataset"):
        show_csv(
            PROCESSED / "autoencoder_predictions.csv"
        )

# ==========================================
# 11. MODEL EVALUATION
# ==========================================

with tabs[4]:

    st.subheader("Model Performance Evaluation")

    st.markdown("### Isolation Forest and baseline")

    show_csv(
        RESULTS / "model_evaluation_metrics.csv"
    )

    show_image(
        "model_performance_comparison.png"
    )

    st.markdown("### LSTM and forecasting baselines")

    show_csv(
        RESULTS / "lstm_metrics.csv"
    )

    show_image(
        "lstm_model_comparison.png"
    )

    st.markdown("### Autoencoder detection rates")

    show_csv(
        RESULTS / "autoencoder_summary.csv"
    )

    st.info(
        "Anomaly detection rates are not classification "
        "accuracy. The models use different evaluation "
        "objectives and should not be directly ranked "
        "using these metrics."
    )

# ==========================================
# 12. ABOUT PROJECT
# ==========================================

with tabs[5]:

    st.subheader("Project Overview")

    st.markdown("""
    ### Research objective

    Investigate machine learning and deep learning
    techniques for network anomaly detection and
    latency forecasting in wireless environments.

    ### System architecture

    1. Wireless network measurement using ICMP
    2. Data collection and preprocessing
    3. Rolling-window feature engineering
    4. Isolation Forest anomaly detection
    5. LSTM latency forecasting
    6. Autoencoder anomaly detection
    7. Interactive performance visualization

    ### Experimental conditions

    - Normal network operation
    - High network traffic
    - Weak wireless signal
    - Network interruption
    - Network recovery

    ### Limitations

    - Small experimental dataset
    - Consumer Wi-Fi test environment
    - ICMP-based measurements
    - Proxy anomaly labels
    - Offline model results
    - No industrial deployment validation

    ### Future development

    - Real-time model inference
    - Industrial wireless testbed validation
    - Additional network-layer measurements
    - Repeated independent experiments
    - Embedded network monitoring
    """)

st.divider()

st.caption(
    "Industrial Wireless Network Intelligence | "
    "Machine Learning & Network Engineering Research"
)
