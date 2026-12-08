
from pathlib import Path

import pandas as pd
import matplotlib

# Save graphs without opening separate windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data/raw/network_measurements.csv"

RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_FILE)

print("\n===== DATASET PREVIEW =====")
print(df.head())

print("\n===== DATASET INFORMATION =====")
df.info()

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())


# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values("timestamp").reset_index(drop=True)

latency = df["latency_ms"].dropna()

if latency.empty:
    raise ValueError("No valid latency measurements found.")


# ==========================================
# 4. NETWORK PERFORMANCE METRICS
# ==========================================

mean_latency = latency.mean()

median_latency = latency.median()

min_latency = latency.min()

max_latency = latency.max()

std_latency = latency.std()

p95_latency = latency.quantile(0.95)

p99_latency = latency.quantile(0.99)

packet_loss = (
    1 - df["packet_received"].mean()
) * 100

rtt_variation = (
    df["latency_ms"].diff().abs().mean()
)


# ==========================================
# 5. DISPLAY STATISTICAL RESULTS
# ==========================================

print("\n===== NETWORK PERFORMANCE =====")

print(f"Total samples: {len(df)}")

print(f"Mean RTT: {mean_latency:.2f} ms")

print(f"Median RTT: {median_latency:.2f} ms")

print(f"Minimum RTT: {min_latency:.2f} ms")

print(f"Maximum RTT: {max_latency:.2f} ms")

print(f"Standard deviation: {std_latency:.2f} ms")

print(f"P95 RTT: {p95_latency:.2f} ms")

print(f"P99 RTT: {p99_latency:.2f} ms")

print(f"Estimated packet loss: {packet_loss:.2f}%")

print(f"Mean RTT variation: {rtt_variation:.2f} ms")


# ==========================================
# 6. GRAPH 1: NETWORK LATENCY OVER TIME
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    df["sample_id"],
    df["latency_ms"],
    marker="o",
    color="blue",
    label="Network RTT"
)

plt.axhline(
    mean_latency,
    color="red",
    linestyle="--",
    label="Mean RTT"
)

plt.xlabel("Sample Number")

plt.ylabel("Round-trip Time (ms)")

plt.title("Network Latency Over Time")

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "latency_over_time.png",
    dpi=300
)

plt.close()

print("\nGraph 1 saved: latency_over_time.png")


# ==========================================
# 7. GRAPH 2: LATENCY DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

plt.hist(
    latency,
    bins=15,
    color="skyblue",
    edgecolor="black"
)

plt.xlabel("Round-trip Time (ms)")

plt.ylabel("Frequency")

plt.title("Network Latency Distribution")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "latency_distribution.png",
    dpi=300
)

plt.close()

print("Graph 2 saved: latency_distribution.png")


# ==========================================
# 8. GRAPH 3: LATENCY BOXPLOT
# ==========================================

plt.figure(figsize=(6, 5))

plt.boxplot(
    latency,
    patch_artist=True,
    boxprops=dict(facecolor="lightblue"),
    medianprops=dict(color="red")
)

plt.ylabel("Round-trip Time (ms)")

plt.title("Network Latency Boxplot")

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "latency_boxplot.png",
    dpi=300
)

plt.close()

print("Graph 3 saved: latency_boxplot.png")


# ==========================================
# 9. SAVE NETWORK PERFORMANCE STATISTICS
# ==========================================

statistics = {
    "total_samples": len(df),
    "mean_rtt_ms": mean_latency,
    "median_rtt_ms": median_latency,
    "minimum_rtt_ms": min_latency,
    "maximum_rtt_ms": max_latency,
    "standard_deviation_ms": std_latency,
    "p95_rtt_ms": p95_latency,
    "p99_rtt_ms": p99_latency,
    "estimated_packet_loss_percent": packet_loss,
    "mean_rtt_variation_ms": rtt_variation
}

statistics_df = pd.DataFrame([statistics])

statistics_df.to_csv(
    RESULTS_DIR / "network_statistics.csv",
    index=False
)

print("Statistics saved: network_statistics.csv")


# ==========================================
# 10. COMPLETION MESSAGE
# ==========================================

print("\n==========================================")
print("Analysis completed successfully!")
print(f"Results saved in: {RESULTS_DIR}")
print("==========================================")
