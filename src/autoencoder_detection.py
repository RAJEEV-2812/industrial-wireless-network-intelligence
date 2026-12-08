
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.manual_seed(42)
np.random.seed(42)

DATA_DIR = Path("data/raw/experiments")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
PROCESSED_DIR = Path("data/processed")

for folder in [RESULTS_DIR, MODELS_DIR, PROCESSED_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 50
WINDOW = 5

print("Computing device:", DEVICE)

# ==========================================
# 2. LOAD EXPERIMENTS
# ==========================================

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise ValueError("No experiment files found.")

df = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

df = df.sort_values(
    ["experiment_id", "sample_id"]
).reset_index(drop=True)

print("\nTotal measurements:", len(df))
print("Total experiments:", df["experiment_id"].nunique())

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

FEATURES = [
    "gateway_rtt_ms",
    "internet_rtt_ms",
    "gateway_received",
    "internet_received"
]

for target in ["gateway", "internet"]:

    rtt = f"{target}_rtt_ms"
    received = f"{target}_received"

    mean_col = f"{target}_rolling_mean"
    std_col = f"{target}_rolling_std"
    loss_col = f"{target}_loss_rate"

    df[mean_col] = df.groupby(
        "experiment_id"
    )[rtt].transform(
        lambda x: x.rolling(WINDOW, min_periods=2).mean()
    )

    df[std_col] = df.groupby(
        "experiment_id"
    )[rtt].transform(
        lambda x: x.rolling(WINDOW, min_periods=2).std()
    )

    df[loss_col] = df.groupby(
        "experiment_id"
    )[received].transform(
        lambda x: 100 * (
            1 - x.rolling(WINDOW, min_periods=1).mean()
        )
    )

    FEATURES.extend([
        mean_col,
        std_col,
        loss_col
    ])

df = df[
    df.groupby("experiment_id").cumcount() >= WINDOW - 1
].copy()

# ==========================================
# 4. NORMAL TRAINING DATA
# ==========================================

normal_ids = sorted(
    df.loc[
        df["condition"] == "normal",
        "experiment_id"
    ].unique()
)

if len(normal_ids) < 2:
    raise ValueError(
        "At least two normal experiments are required."
    )

normal = df[
    df["experiment_id"] == normal_ids[0]
].copy()

split = int(len(normal) * 0.8)

train = normal.iloc[:split - WINDOW].copy()
calibration = normal.iloc[split:].copy()

if len(train) < 20 or len(calibration) < 10:
    raise ValueError("Insufficient normal measurements.")

# ==========================================
# 5. PREPROCESSING
# ==========================================

imputer = SimpleImputer(
    strategy="median",
    keep_empty_features=True
)

scaler = StandardScaler()

X_train = imputer.fit_transform(train[FEATURES])
X_train = scaler.fit_transform(X_train)

X_calibration = scaler.transform(
    imputer.transform(calibration[FEATURES])
)

X_all = scaler.transform(
    imputer.transform(df[FEATURES])
)

X_train = torch.tensor(
    X_train, dtype=torch.float32
).to(DEVICE)

X_calibration = torch.tensor(
    X_calibration, dtype=torch.float32
).to(DEVICE)

X_all = torch.tensor(
    X_all, dtype=torch.float32
).to(DEVICE)

# ==========================================
# 6. AUTOENCODER ARCHITECTURE
# ==========================================

class Autoencoder(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4)
        )

        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_size)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder(len(FEATURES)).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

criterion = nn.MSELoss()

# ==========================================
# 7. MODEL TRAINING
# ==========================================

history = []

print("\n===== AUTOENCODER TRAINING =====")

for epoch in range(EPOCHS):

    model.train()
    optimizer.zero_grad()

    reconstructed = model(X_train)
    loss = criterion(reconstructed, X_train)

    loss.backward()
    optimizer.step()

    history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {loss.item():.6f}"
        )

# ==========================================
# 8. ANOMALY THRESHOLD
# ==========================================

model.eval()

with torch.no_grad():

    calibration_errors = torch.mean(
        (X_calibration - model(X_calibration)) ** 2,
        dim=1
    ).cpu().numpy()

    all_errors = torch.mean(
        (X_all - model(X_all)) ** 2,
        dim=1
    ).cpu().numpy()

threshold = float(
    np.percentile(calibration_errors, 95)
)

df["reconstruction_error"] = all_errors

df["autoencoder_anomaly"] = (
    all_errors > threshold
).astype(int)

df["evaluation_split"] = np.where(
    df["experiment_id"] == normal_ids[0],
    "development",
    "independent"
)

print(f"\nAnomaly threshold: {threshold:.6f}")

# ==========================================
# 9. INDEPENDENT EXPERIMENT SUMMARY
# ==========================================

independent = df[
    df["evaluation_split"] == "independent"
]

summary = independent.groupby("condition").agg(
    samples=("autoencoder_anomaly", "size"),
    anomalies=("autoencoder_anomaly", "sum"),
    mean_error=("reconstruction_error", "mean")
)

summary["anomaly_rate_percent"] = (
    100 * summary["anomalies"] / summary["samples"]
)

print("\n===== AUTOENCODER RESULTS =====")
print(summary.round(3))

# ==========================================
# 10. SAVE MODEL AND RESULTS
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": len(FEATURES),
        "threshold": threshold
    },
    MODELS_DIR / "autoencoder.pth"
)

joblib.dump(
    {
        "imputer": imputer,
        "scaler": scaler,
        "features": FEATURES,
        "window_size": WINDOW,
        "threshold": threshold
    },
    MODELS_DIR / "autoencoder_preprocessing.joblib"
)

df.to_csv(
    PROCESSED_DIR / "autoencoder_predictions.csv",
    index=False
)

summary.to_csv(
    RESULTS_DIR / "autoencoder_summary.csv"
)

pd.DataFrame({
    "epoch": range(1, EPOCHS + 1),
    "loss": history
}).to_csv(
    RESULTS_DIR / "autoencoder_training_history.csv",
    index=False
)

# ==========================================
# 11. VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS + 1), history)
plt.title("Autoencoder Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Reconstruction Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "autoencoder_training_loss.png",
    dpi=200
)
plt.close()

plt.figure(figsize=(10, 5))

summary["anomaly_rate_percent"].plot(
    kind="bar",
    color="steelblue"
)

plt.title("Autoencoder Anomaly Rate by Condition")
plt.ylabel("Anomaly Rate (%)")
plt.xlabel("Network Condition")
plt.xticks(rotation=25)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "autoencoder_anomaly_rates.png",
    dpi=200
)
plt.close()

plt.figure(figsize=(12, 6))

for condition, group in independent.groupby("condition"):

    plt.scatter(
        group.index,
        group["reconstruction_error"],
        s=8,
        alpha=0.6,
        label=condition
    )

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Anomaly threshold"
)

plt.title("Network Reconstruction Errors")
plt.xlabel("Measurement Index")
plt.ylabel("Reconstruction Error")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "autoencoder_reconstruction_error.png",
    dpi=200
)
plt.close()

print("\nAutoencoder completed successfully!")
