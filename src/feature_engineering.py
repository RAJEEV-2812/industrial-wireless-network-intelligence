
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

# Prevent graph windows from blocking execution
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "data/raw/network_measurements.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data/processed/network_features.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results"

WINDOW_SIZE = 5


# ==========================================
# 2. LOAD RAW NETWORK DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values("timestamp").reset_index(drop=True)

print("\n===== ORIGINAL DATASET =====")
print(df.head())

print(f"\nOriginal dataset shape: {df.shape}")


# ==========================================
# 3. LATENCY DIFFERENCE
# ==========================================

df["latency_diff"] = df["latency_ms"].diff()


# ==========================================
# 4. ROLLING STATISTICAL FEATURES
# ==========================================

rolling = df["latency_ms"].rolling(
    window=WINDOW_SIZE,
    min_periods=2
)

df["rolling_mean"] = rolling.mean()

df["rolling_std"] = rolling.std()

df["rolling_min"] = rolling.min()

df["rolling_max"] = rolling.max()

df["rolling_p95"] = rolling.quantile(0.95)


# ==========================================
# 5. ROLLING PROBE LOSS RATE
# ==========================================

df["rolling_loss_rate"] = (
    1 - df["packet_received"]
    .rolling(WINDOW_SIZE)
    .mean()
) * 100


# ==========================================
# 6. ROLLING RTT VARIATION
# ==========================================

df["rolling_rtt_variation"] = (
    df["latency_diff"]
    .abs()
    .rolling(
        WINDOW_SIZE - 1,
        min_periods=2
    )
    .mean()
)


# ==========================================
# 7. HISTORICAL LATENCY FEATURES
# ==========================================

for lag in range(1, 4):

    df[f"latency_lag_{lag}"] = (
        df["latency_ms"].shift(lag)
    )


# ==========================================
# 8. DATA CLEANING
# ==========================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

# Remove initial incomplete rolling windows
df = df.iloc[WINDOW_SIZE - 1:].copy()

df = df.reset_index(drop=True)


# ==========================================
# 9. SAVE PROCESSED DATASET
# ==========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==========================================
# 10. DISPLAY FEATURE INFORMATION
# ==========================================

print("\n===== ENGINEERED FEATURES =====")

print(df.head())

print("\n===== DATASET SHAPE =====")

print(df.shape)

print("\n===== FEATURE NAMES =====")

for column in df.columns:
    print(column)

print("\n===== FEATURE STATISTICS =====")

print(df.describe())

print("\n===== MISSING VALUES =====")

print(df.isnull().sum())

print(f"\nDataset saved to: {OUTPUT_FILE}")


# ==========================================
# 11. VISUALIZE ROLLING LATENCY
# ==========================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

plt.figure(figsize=(12, 6))

plt.plot(
    df["sample_id"],
    df["latency_ms"],
    color="blue",
    alpha=0.6,
    label="Original RTT"
)

plt.plot(
    df["sample_id"],
    df["rolling_mean"],
    color="red",
    linewidth=2,
    label="Rolling Mean"
)

plt.plot(
    df["sample_id"],
    df["rolling_p95"],
    color="green",
    linestyle="--",
    label="Rolling P95"
)

plt.xlabel("Sample Number")

plt.ylabel("Round-trip Time (ms)")

plt.title("Network Feature Engineering")

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "network_features.png",
    dpi=300
)

plt.close()

print("\nGraph saved: network_features.png")


# ==========================================
# 12. VISUALIZE NETWORK VARIABILITY
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    df["sample_id"],
    df["rolling_std"],
    color="purple",
    label="Rolling Standard Deviation"
)

plt.plot(
    df["sample_id"],
    df["rolling_rtt_variation"],
    color="orange",
    label="Rolling RTT Variation"
)

plt.xlabel("Sample Number")

plt.ylabel("Variation (ms)")

plt.title("Network Stability Analysis")

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "network_stability.png",
    dpi=300
)

plt.close()

print("Graph saved: network_stability.png")


# ==========================================
# 13. COMPLETION MESSAGE
# ==========================================

print("\n========================================")

print("Feature engineering completed successfully!")

print(f"Processed samples: {len(df)}")

print(f"Total columns: {len(df.columns)}")

print("========================================")
