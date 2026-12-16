
import platform
import subprocess
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


# Configuration
TARGET_IP = "8.8.8.8"
NUM_SAMPLES = 60
INTERVAL = 1

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = PROJECT_ROOT / "data/raw/network_measurements.csv"


# Measure network round-trip time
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

        return latency

    return None


# Collect network measurements
def collect_data():

    records = []

    print("Starting network monitoring...")
    print(f"Target IP: {TARGET_IP}")

    for i in range(NUM_SAMPLES):

        timestamp = datetime.now().astimezone().isoformat()
        latency = measure_latency(TARGET_IP)

        record = {
            "sample_id": i + 1,
            "timestamp": timestamp,
            "target_ip": TARGET_IP,
            "latency_ms": latency,
            "packet_received": int(latency is not None)
        }

        records.append(record)

        print(
            f"Sample {i + 1}/{NUM_SAMPLES} | "
            f"RTT: {latency} ms"
        )

        time.sleep(INTERVAL)

    return pd.DataFrame(records)


# Main program
if __name__ == "__main__":

    df = collect_data()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nData collection completed!")
    print(f"Dataset saved to: {OUTPUT_FILE}")

    print("\nFirst five measurements:")
    print(df.head())
