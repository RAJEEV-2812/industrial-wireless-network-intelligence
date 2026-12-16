# Industrial Wireless Network Intelligence

### Machine Learning-Based Anomaly Detection and Network Latency Forecasting

![Python](https://img.shields.io/badge/Python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

## Overview

An AI-powered network intelligence research prototype designed to investigate network performance monitoring, anomaly detection, and latency forecasting for industrial wireless communication applications.

The system combines network-layer measurements, statistical feature engineering, machine learning, deep learning, and interactive visualization.

## Key Features

- Automated ICMP-based network monitoring.
- Gateway and internet latency measurement.
- Probe loss and RTT variation analysis.
- Controlled network experiments.
- Rolling-window statistical feature engineering.
- Isolation Forest anomaly detection.
- LSTM-based latency forecasting.
- Autoencoder-based anomaly detection.
- Statistical and forecasting baseline comparisons.
- Interactive Streamlit dashboard.

## Experimental Results

The project collected 2,400 raw measurements across eight experimental sessions covering five intended network conditions. The final session was collected after the reported model evaluations.

### LSTM Forecasting Performance

| Model | MAE (ms) | RMSE (ms) | R² |
|---|---:|---:|---:|
| LSTM | **9.79** | **14.14** | **0.2314** |
| Persistence baseline | 13.20 | 19.55 | -0.4686 |
| Training median baseline | 12.35 | 16.14 | -0.0011 |

The LSTM achieved a **25.8% reduction in MAE** compared with the persistence baseline on the reported test dataset.

![LSTM Performance](results/lstm_model_comparison.png)

### Network Latency Prediction

![Latency Prediction](results/lstm_latency_prediction.png)

### Autoencoder Anomaly Detection

![Autoencoder Results](results/autoencoder_anomaly_rates.png)

The Autoencoder flagged 63.85% of measurements in the intended weak-signal experiments as anomalous. Gateway measurement inconsistencies may have contributed to this result.

Detection rates do not represent validated classification accuracy.

### Isolation Forest Evaluation

![Anomaly Detection Comparison](results/detection_rate_comparison.png)

## System Architecture

Network Environment → ICMP Monitoring → Experimental Data → Feature Engineering → Machine Learning Models → Model Evaluation → Streamlit Dashboard

See the [complete system architecture](research/architecture.md).

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Networking | ICMP, TCP/IP, RTT analysis |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, Isolation Forest |
| Deep Learning | PyTorch, LSTM, Autoencoder |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Development | VS Code, Git |

## Project Structure

    industrial-wireless-network-intelligence/
    ├── dashboard/
    │   └── app.py
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── models/
    ├── research/
    │   ├── architecture.md
    │   └── research_report.md
    ├── results/
    ├── src/
    │   ├── network_monitor.py
    │   ├── analyze_monitor.py
    │   ├── feature_engineering.py
    │   ├── controlled_experiments.py
    │   ├── anomaly_detection.py
    │   ├── model_evaluation.py
    │   ├── lstm_prediction.py
    │   └── autoencoder_detection.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

Clone the repository or download its source code.

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows:

    .\.venv\Scripts\Activate.ps1

Activate the environment on macOS / Linux:

    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

## Running the Dashboard

From the project root:

    python -m streamlit run dashboard/app.py

Open http://localhost:8501 in your browser.

The dashboard requires the recorded experimental datasets and generated result files.

## Collecting New Network Measurements

    python src/controlled_experiments.py

Available experimental conditions:

1. Normal operation
2. High traffic
3. Weak signal
4. Interruption
5. Recovery

Verify the active network gateway before collecting measurements.

## Research Documentation

- [Technical Research Report](research/research_report.md)
- [System Architecture](research/architecture.md)

## Research Limitations

This project is a preliminary research prototype.

- Experiments were conducted in a non-industrial wireless environment.
- Some gateway measurements may contain configuration inconsistencies.
- Wireless signal degradation was not independently verified using RSSI.
- Reliable binary anomaly ground truth was unavailable.
- The dataset contains a limited number of independent experimental sessions.
- The dashboard presents offline model results.
- Industrial real-time performance has not been validated.

## Future Development

- Real-time network monitoring and inference.
- Automatic gateway discovery.
- Wireless RSSI and retransmission analysis.
- Embedded network monitoring using C/C++.
- Industrial wireless protocol integration.
- Controlled fault injection and independent validation.
- Industrial communication testbed integration.

## Application Areas

- Industrial wireless communication.
- Industrial Internet of Things.
- Network performance monitoring.
- Intelligent network management.
- Predictive network diagnostics.
- Machine learning for communication systems.

## Author

MSc Data Science | B.Tech Mechanical Engineering

Research interests: Industrial Wireless Communication, Network Engineering, Embedded Systems, Machine Learning and Deep Learning.