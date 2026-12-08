# Machine Learning-Based Anomaly Detection and Performance Prediction in Industrial Wireless Networks

## 1. Abstract

Reliable wireless communication is an important requirement for industrial automation, Industrial Internet of Things (IIoT), and distributed control systems.

This project investigates machine learning and deep learning techniques for detecting abnormal network behavior and forecasting network latency.

A Python-based network monitoring framework was developed to collect Internet Control Message Protocol (ICMP) measurements from a local gateway and an internet endpoint.

Three artificial intelligence models were implemented:

- Isolation Forest for unsupervised anomaly detection.
- Long Short-Term Memory (LSTM) for latency forecasting.
- Autoencoder for reconstruction-based anomaly detection.

The LSTM achieved a Mean Absolute Error (MAE) of 9.79 ms, representing a 25.8% reduction compared with the persistence baseline on the reported test dataset.

An interactive Streamlit dashboard was developed to visualize network measurements, anomaly detection results, and forecasting performance.

The system represents a preliminary research prototype for industrial wireless network intelligence, evaluated using a non-industrial wireless environment.

## 2. Introduction

Industrial wireless communication systems require reliable connectivity, predictable latency, and effective fault detection.

Network performance may be affected by:

- Network congestion.
- Wireless signal degradation.
- Environmental interference.
- Communication interruptions.
- Changes in network traffic.

Conventional threshold-based monitoring may struggle to characterize complex and changing network behavior.

Machine learning provides an alternative approach by learning statistical patterns from network measurements and identifying deviations from expected behavior.

## 3. Research Objectives

The primary objectives of this project are:

1. Develop an automated network monitoring framework.
2. Collect network performance measurements under different intended operating conditions.
3. Extract statistical and temporal network features.
4. Implement unsupervised anomaly detection.
5. Develop a deep learning model for latency forecasting.
6. Compare forecasting performance against conventional baselines.
7. Develop an interactive network intelligence dashboard.
8. Identify limitations and opportunities for industrial deployment.

## 4. System Architecture

The proposed system consists of the following components:

- Network measurement layer.
- Experimental data collection.
- Data preprocessing.
- Statistical feature engineering.
- Machine learning and deep learning models.
- Performance evaluation.
- Interactive visualization.

The complete architecture is available in [architecture.md](architecture.md).

## 5. Experimental Methodology

### 5.1 Network Monitoring

The monitoring framework uses ICMP echo requests to measure connectivity and round-trip time (RTT).

Measurements are collected from:

- A local network gateway.
- An external internet endpoint.

The recorded parameters include timestamps, experiment identifiers, network conditions, round-trip times, and probe reception status.

### 5.2 Experimental Dataset

The project collected 2,400 raw measurements across eight experimental sessions.

| Intended condition | Experiments | Measurements |
|---|---:|---:|
| Normal operation | 2 | 600 |
| High traffic | 1 | 300 |
| Weak signal | 2 | 600 |
| Interruption | 2 | 600 |
| Recovery | 1 | 300 |
| Total | 8 | 2,400 |

The condition names describe the intended experimental scenarios and do not constitute verified anomaly ground truth.

The final 300-measurement interruption experiment was collected after the model results reported below were generated.

### 5.3 Feature Engineering

Statistical features were extracted using rolling windows of five measurements.

Features include:

- Gateway and internet RTT.
- Probe reception indicators.
- Rolling mean latency.
- Rolling standard deviation.
- Rolling maximum latency.
- Rolling latency percentiles.
- RTT variation.
- Rolling probe loss rate.

Individual models use different subsets of these features.

Missing values were handled through imputation where appropriate. Feature scaling was applied to the neural network models.

## 6. Machine Learning Models

### 6.1 Isolation Forest

Isolation Forest is an unsupervised anomaly detection algorithm that identifies unusual observations through randomized partitioning of the feature space.

The model was trained using normal network measurements.

Configuration:

- Number of estimators: 200.
- Contamination parameter: 0.05.
- Random seed: 42.
- Rolling feature window: five measurements.

Independent experimental measurements were evaluated using the trained model.

### 6.2 Long Short-Term Memory Network

The LSTM model was developed to forecast internet RTT using historical network measurements.

Configuration:

- Input sequence length: 10.
- Hidden layer size: 32.
- Training epochs: up to 30.
- Batch size: 32.
- Optimizer: Adam.
- Learning rate: 0.001.
- Loss function: Mean Squared Error.

The model was compared against persistence and training median forecasting baselines.

The intended evaluation design separates experimental sessions to reduce leakage between training and testing datasets.

### 6.3 Autoencoder

The Autoencoder learns a compressed representation of normal network behavior and reconstructs its input features.

Observations with high reconstruction errors are flagged as potentially anomalous.

Architecture:

10 → 16 → 8 → 4 → 8 → 16 → 10

Configuration:

- Input features: 10.
- Latent dimensions: 4.
- Training epochs: 50.
- Optimizer: Adam.
- Learning rate: 0.001.
- Anomaly threshold: 95th percentile of calibration reconstruction errors.

## 7. Experimental Results

### 7.1 LSTM Latency Forecasting

| Model | MAE (ms) | RMSE (ms) | R² |
|---|---:|---:|---:|
| LSTM | 9.79 | 14.14 | 0.2314 |
| Persistence baseline | 13.20 | 19.55 | -0.4686 |
| Training median baseline | 12.35 | 16.14 | -0.0011 |

The LSTM achieved:

- 25.8% lower MAE than the persistence baseline.
- 20.7% lower MAE than the training median baseline.
- Lower RMSE than both forecasting baselines.
- Positive R² on the reported test dataset.

These results demonstrate preliminary forecasting improvements, although the relatively low R² indicates that considerable latency variability remains unexplained.

![LSTM Model Comparison](../results/lstm_model_comparison.png)

![LSTM Latency Prediction](../results/lstm_latency_prediction.png)

### 7.2 Autoencoder Anomaly Detection

| Intended condition | Evaluated samples | Flagged anomalies | Detection rate |
|---|---:|---:|---:|
| Normal | 296 | 26 | 8.78% |
| High traffic | 296 | 21 | 7.09% |
| Weak signal | 592 | 378 | 63.85% |
| Interruption | 296 | 43 | 14.53% |
| Recovery | 296 | 36 | 12.16% |
| Total | 1,776 | 504 | 28.38% |

The Autoencoder produced its highest anomaly detection rate in the intended weak-signal experiments.

However, gateway measurement inconsistencies may have contributed substantially to this result. Therefore, the detection rate cannot be attributed exclusively to wireless signal degradation.

![Autoencoder Anomaly Rates](../results/autoencoder_anomaly_rates.png)

### 7.3 Isolation Forest Evaluation

The Isolation Forest was evaluated across the available experimental conditions.

Condition-based detection rates and statistical baseline comparisons were generated.

![Detection Rate Comparison](../results/detection_rate_comparison.png)

Binary classification metrics, including precision, recall, F1-score, and classification accuracy, were unavailable because the required positive proxy labels were absent.

Consequently, anomaly detection rates are reported as descriptive results rather than validated classification performance.

## 8. Network Intelligence Dashboard

An interactive dashboard was implemented using Streamlit and Plotly.

The dashboard provides:

- Gateway and internet latency statistics.
- Probe loss monitoring.
- Experimental condition filtering.
- Latency distribution visualization.
- Isolation Forest evaluation results.
- LSTM forecasting results.
- Autoencoder reconstruction error analysis.
- Experimental data export.

The dashboard operates using recorded measurements and saved model outputs rather than real-time inference.

## 9. Discussion

The experimental results demonstrate the feasibility of combining network monitoring with machine learning and deep learning techniques.

The LSTM achieved lower forecasting errors than both conventional baselines on the reported test dataset.

The Autoencoder demonstrated sensitivity to unusual measurement patterns, particularly within the intended weak-signal experiments.

However, the anomaly detection results require careful interpretation because some experiments contained gateway failures without corresponding internet connectivity failures.

Subsequent connectivity checks confirmed that the correct gateway was reachable. Incorrect gateway configuration is therefore a plausible explanation for some earlier measurements, although the gateway used in every historical experiment cannot be retrospectively confirmed.

## 10. Research Limitations

The main limitations of this study are:

- Limited dataset size and number of independent experiments.
- Non-industrial wireless test environment.
- Potential gateway address inconsistencies.
- Unverified wireless signal strength.
- Incomplete interruption validation.
- Absence of reliable binary anomaly ground truth.
- ICMP-based measurements rather than comprehensive network telemetry.
- Limited hyperparameter optimization.
- Lack of industrial real-time performance validation.
- Offline dashboard and model evaluation.

The results should therefore be interpreted as preliminary prototype findings rather than evidence of industrial deployment readiness.

## 11. Future Work

Future development could include:

- Automatic gateway discovery and validation.
- Real-time network monitoring and inference.
- Received Signal Strength Indicator (RSSI) measurements.
- Wireless retransmission and channel utilization monitoring.
- Controlled network fault injection.
- Repeated experiments across independent network environments.
- Embedded network monitoring using C and C++.
- Industrial wireless protocol integration.
- Evaluation of inference latency and computational requirements.
- Integration with industrial wireless communication testbeds.

## 12. Conclusion

This project presents an AI-powered network intelligence prototype combining network measurement, statistical feature engineering, unsupervised anomaly detection, deep learning-based latency forecasting, and interactive visualization.

The reported LSTM results demonstrate preliminary improvements over conventional forecasting baselines.

The anomaly detection models provide a foundation for identifying unusual network measurement patterns, although additional controlled experiments are required to establish reliable detection accuracy.

The project provides a practical foundation for further research in intelligent industrial wireless communication systems.

## 13. References

1. Liu, F. T., Ting, K. M., and Zhou, Z. H. (2008). Isolation Forest. IEEE International Conference on Data Mining.

2. Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.

3. Hinton, G. E., and Salakhutdinov, R. R. (2006). Reducing the Dimensionality of Data with Neural Networks. Science, 313(5786), 504–507.

4. Postel, J. (1981). Internet Control Message Protocol. RFC 792.

5. PyTorch Documentation. https://pytorch.org/docs/

6. Scikit-learn Documentation. https://scikit-learn.org/

7. Streamlit Documentation. https://docs.streamlit.io/