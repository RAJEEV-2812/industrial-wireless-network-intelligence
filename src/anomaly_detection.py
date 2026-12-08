
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_DIR = PROJECT_ROOT / "data/raw/experiments"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

for directory in [
    PROCESSED_DIR,
    MODELS_DIR,
    RESULTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 5
RANDOM_STATE = 42


# ==========================================
# 2. LOAD EXPERIMENTAL DATASETS
# ==========================================

files = sorted(EXPERIMENT_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        "No experimental CSV files found."
    )

datasets = []

for file in files:

    experiment = pd.read_csv(file)

    datasets.append(experiment)

    print(f"Loaded: {file.name}")

df = pd.concat(datasets, ignore_index=True)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values(
    ["experiment_id", "timestamp"]
).reset_index(drop=True)

print("\n===== COMBINED DATASET =====")

print(f"Total measurements: {len(df)}")

print("\nSamples per condition:")
print(df["condition"].value_counts())

print("\nIndependent experiments:")
print(df["experiment_id"].nunique())


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

def create_features(group):

    group = group.copy()

    for target in ["gateway", "internet"]:

        rtt = group[f"{target}_rtt_ms"]

        received = group[f"{target}_received"]

        rolling = rtt.rolling(
            WINDOW_SIZE,
            min_periods=2
        )

        group[f"{target}_rolling_mean"] = (
            rolling.mean()
        )

        group[f"{target}_rolling_std"] = (
            rolling.std()
        )

        group[f"{target}_rolling_max"] = (
            rolling.max()
        )

        group[f"{target}_rolling_p95"] = (
            rolling.quantile(0.95)
        )

        group[f"{target}_rtt_variation"] = (
            rtt.diff().abs()
            .rolling(
                WINDOW_SIZE - 1,
                min_periods=2
            )
            .mean()
        )

        group[f"{target}_loss_rate"] = (
            1 - received.rolling(
                WINDOW_SIZE
            ).mean()
        ) * 100

    # Remove initial incomplete windows
    return group.iloc[WINDOW_SIZE - 1:]


feature_groups = []

for experiment_id, group in df.groupby(
    "experiment_id",
    sort=False
):

    feature_groups.append(
        create_features(group)
    )

df = pd.concat(
    feature_groups,
    ignore_index=True
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)


# ==========================================
# 4. SELECT MACHINE LEARNING FEATURES
# ==========================================

FEATURES = [
    "gateway_rtt_ms",
    "internet_rtt_ms",
    "gateway_received",
    "internet_received",
    "gateway_rolling_mean",
    "internet_rolling_mean",
    "gateway_rolling_std",
    "internet_rolling_std",
    "gateway_rolling_max",
    "internet_rolling_max",
    "gateway_rolling_p95",
    "internet_rolling_p95",
    "gateway_rtt_variation",
    "internet_rtt_variation",
    "gateway_loss_rate",
    "internet_loss_rate"
]

print("\n===== MACHINE LEARNING FEATURES =====")

for feature in FEATURES:
    print(feature)


# ==========================================
# 5. SELECT NORMAL TRAINING DATA
# ==========================================

normal_data = df[
    df["condition"] == "normal"
].copy()

if len(normal_data) < 20:
    raise ValueError(
        "Not enough normal network samples."
    )

X_train = normal_data[FEATURES]

X_all = df[FEATURES]

print("\n===== TRAINING DATA =====")

print(f"Normal training samples: {len(X_train)}")

print(f"Total samples to score: {len(X_all)}")

print(f"Number of features: {len(FEATURES)}")


# ==========================================
# 6. BUILD MACHINE LEARNING PIPELINE
# ==========================================

model = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True,
            keep_empty_features=True
        )
    ),
    (
        "isolation_forest",
        IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])


# ==========================================
# 7. TRAIN THE MODEL
# ==========================================

print("\nTraining Isolation Forest...")

model.fit(X_train)

print("Model training completed!")


# ==========================================
# 8. DETECT NETWORK ANOMALIES
# ==========================================

df["prediction"] = model.predict(X_all)

df["anomaly_score"] = (
    -model.decision_function(X_all)
)

df["is_anomaly"] = (
    df["prediction"] == -1
).astype(int)

df["network_status"] = np.where(
    df["is_anomaly"] == 1,
    "Anomaly",
    "Normal"
)


# ==========================================
# 9. ANALYZE DETECTION RESULTS
# ==========================================

total_samples = len(df)

total_anomalies = df["is_anomaly"].sum()

anomaly_percentage = (
    total_anomalies / total_samples
) * 100

print("\n===== ANOMALY DETECTION RESULTS =====")

print(f"Total samples: {total_samples}")

print(f"Detected anomalies: {total_anomalies}")

print(
    f"Anomaly percentage: "
    f"{anomaly_percentage:.2f}%"
)

summary = df.groupby("condition").agg(
    total_samples=("is_anomaly", "size"),
    detected_anomalies=("is_anomaly", "sum"),
    mean_internet_rtt=("internet_rtt_ms", "mean"),
    mean_gateway_rtt=("gateway_rtt_ms", "mean")
)

summary["anomaly_rate_percent"] = (
    summary["detected_anomalies"]
    / summary["total_samples"]
) * 100

print("\n===== RESULTS BY CONDITION =====")

print(summary.to_string())


# ==========================================
# 10. SAVE MODEL AND DATASETS
# ==========================================

joblib.dump(
    {
        "model": model,
        "features": FEATURES,
        "window_size": WINDOW_SIZE
    },
    MODELS_DIR / "isolation_forest.joblib"
)

df.to_csv(
    PROCESSED_DIR / "anomaly_predictions.csv",
    index=False
)

summary.to_csv(
    RESULTS_DIR / "anomaly_summary.csv"
)

print("\nModel and datasets saved!")


# ==========================================
# 11. GRAPH 1: DETECTED LATENCY ANOMALIES
# ==========================================

plt.figure(figsize=(15, 6))

normal = df[
    (df["is_anomaly"] == 0)
    & df["internet_rtt_ms"].notna()
]

anomalies = df[
    (df["is_anomaly"] == 1)
    & df["internet_rtt_ms"].notna()
]

plt.scatter(
    normal.index,
    normal["internet_rtt_ms"],
    color="green",
    s=12,
    alpha=0.6,
    label="Normal"
)

plt.scatter(
    anomalies.index,
    anomalies["internet_rtt_ms"],
    color="red",
    s=25,
    label="Detected anomaly"
)

plt.xlabel("Measurement Index")
plt.ylabel("Internet RTT (ms)")
plt.title("Isolation Forest Network Anomaly Detection")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "anomaly_detection.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. GRAPH 2: ANOMALY SCORES
# ==========================================

plt.figure(figsize=(15, 5))

plt.plot(
    df.index,
    df["anomaly_score"],
    color="purple",
    linewidth=1
)

plt.axhline(
    0,
    color="red",
    linestyle="--",
    label="Anomaly threshold"
)

plt.xlabel("Measurement Index")
plt.ylabel("Anomaly Score")
plt.title("Network Anomaly Scores")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "anomaly_scores.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. GRAPH 3: ANOMALIES BY CONDITION
# ==========================================

plt.figure(figsize=(10, 6))

summary["anomaly_rate_percent"].plot(
    kind="bar",
    color="steelblue",
    edgecolor="black"
)

plt.ylabel("Detected Anomalies (%)")
plt.xlabel("Network Condition")
plt.title("Anomaly Detection by Network Condition")
plt.xticks(rotation=30)
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "anomalies_by_condition.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. COMPLETION
# ==========================================

print("\n========================================")
print("Anomaly detection completed successfully!")
print(f"Model saved in: {MODELS_DIR}")
print(f"Results saved in: {RESULTS_DIR}")
print("========================================")

