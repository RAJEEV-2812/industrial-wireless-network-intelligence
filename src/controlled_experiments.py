
import platform
import subprocess
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "data/raw/experiments"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 300

INTERVAL = 1

INTERNET_IP = "8.8.8.8"


# ==========================================
# 2. EXPERIMENT SELECTION
# ==========================================

print("\n===== CONTROLLED NETWORK EXPERIMENT =====")

conditions = {
    "1": "normal",
    "2": "high_traffic",
    "3": "weak_signal",
    "4": "interruption",
    "5": "recovery"
}

for key, value in conditions.items():
    print(f"{key}. {value}")

choice = input("\nSelect experiment (1-5): ").strip()

if choice not in conditions:
    raise ValueError("Invalid experiment selection.")

condition = conditions[choice]

gateway_ip = input(
    "Enter your default gateway IP: "
).strip()

if not gateway_ip:
    raise ValueError("Gateway IP cannot be empty.")

experiment_id = (
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUTPUT_FILE = OUTPUT_DIR / (
    f"{condition}_{experiment_id}.csv"
)


# ==========================================
# 3. MEASURE NETWORK RTT
# ==========================================

def ping_command(target):
    system = platform.system()
    if system == "Windows":
        return ["ping", "-n", "1", "-w", "1000", target]
    if system == "Darwin":  # macOS: -W is in milliseconds
        return ["ping", "-c", "1", "-W", "1000", target]
    return ["ping", "-c", "1", "-W", "1", target]  # Linux: -W is in seconds


def measure_latency(target):

    result = subprocess.run(
        ping_command(target),
        capture_output=True,
        text=True,
        errors="replace"
    )

    match = re.search(
        r"(?:time|zeit)\s*([=<])\s*(\d+(?:\.\d+)?)\s*ms",
        result.stdout,
        re.IGNORECASE
    )

    if match:

        operator = match.group(1)

        latency = float(match.group(2))

        if operator == "<":
            latency = latency / 2

        return latency, 1

    return None, 0


# ==========================================
# 4. COLLECT NETWORK MEASUREMENTS
# ==========================================

records = []

print(f"\nExperiment: {condition}")
print(f"Gateway: {gateway_ip}")
print(f"Internet target: {INTERNET_IP}")
print(f"Samples: {NUM_SAMPLES}")

input("\nPrepare the experiment and press Enter...")

print("\nStarting data collection...\n")

try:

    for i in range(NUM_SAMPLES):

        timestamp = (
            datetime.now().astimezone().isoformat()
        )

        gateway_rtt, gateway_received = (
            measure_latency(gateway_ip)
        )

        internet_rtt, internet_received = (
            measure_latency(INTERNET_IP)
        )

        record = {
            "experiment_id": experiment_id,
            "sample_id": i + 1,
            "timestamp": timestamp,
            "condition": condition,
            "gateway_rtt_ms": gateway_rtt,
            "gateway_received": gateway_received,
            "internet_rtt_ms": internet_rtt,
            "internet_received": internet_received
        }

        records.append(record)

        print(
            f"Sample {i + 1}/{NUM_SAMPLES} | "
            f"Gateway: {gateway_rtt} ms | "
            f"Internet: {internet_rtt} ms | "
            f"Condition: {condition}"
        )

        time.sleep(INTERVAL)

except KeyboardInterrupt:

    print("\nExperiment stopped by user.")


# ==========================================
# 5. SAVE EXPERIMENTAL DATA
# ==========================================

if not records:
    raise SystemExit("No measurements collected.")

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==========================================
# 6. EXPERIMENT SUMMARY
# ==========================================

gateway_loss = (
    1 - df["gateway_received"].mean()
) * 100

internet_loss = (
    1 - df["internet_received"].mean()
) * 100

print("\n===== EXPERIMENT SUMMARY =====")

print(f"Experiment ID: {experiment_id}")

print(f"Condition: {condition}")

print(f"Total samples: {len(df)}")

print(
    f"Mean gateway RTT: "
    f"{df['gateway_rtt_ms'].mean():.2f} ms"
)

print(
    f"Mean internet RTT: "
    f"{df['internet_rtt_ms'].mean():.2f} ms"
)

print(f"Gateway probe loss: {gateway_loss:.2f}%")

print(f"Internet probe loss: {internet_loss:.2f}%")

print(f"\nDataset saved to: {OUTPUT_FILE}")

print("\nExperiment completed!")
