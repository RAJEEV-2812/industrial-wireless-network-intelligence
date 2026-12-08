
# System Architecture

## Industrial Wireless Network Intelligence

```mermaid
flowchart TD
    A[Wireless Network Environment]
    B[ICMP Network Monitoring]
    C[Experimental CSV Datasets]
    D[Data Preprocessing]
    E[Rolling Window Feature Engineering]
    F[Isolation Forest]
    G[LSTM Neural Network]
    H[Autoencoder Neural Network]
    I[Model Evaluation and Baselines]
    J[Saved Models and Results]
    K[Streamlit Dashboard]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    E --> G
    E --> H
    F --> I
    G --> I
    H --> I
    I --> J
    J --> K
    C --> K
```

## Technology Stack

- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Plotly
- Streamlit
- ICMP and TCP/IP

## Architecture Design

The system collects network measurements from a
local gateway and an internet endpoint.

Statistical features are extracted from sequential
measurements to characterize network behavior.

Three machine learning models perform anomaly
detection and latency forecasting.

Experimental results are evaluated against
statistical and forecasting baselines.

An interactive Streamlit dashboard presents
recorded network measurements and saved model
evaluation results.

## Design Limitations

- Offline processing and visualization
- Limited experimental dataset
- Consumer wireless test environment
- Potential gateway measurement inconsistencies
- No industrial deployment validation
- No validated binary anomaly classification metrics
