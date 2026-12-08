
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_DIR = ROOT / "data/raw/experiments"
PROCESSED_DIR = ROOT / "data/processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

for directory in [
    PROCESSED_DIR,
    MODELS_DIR,
    RESULTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 10
HIDDEN_SIZE = 32
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nComputing device: {DEVICE}")

FEATURES = [
    "gateway_rtt_ms",
    "internet_rtt_ms",
    "gateway_received",
    "internet_received"
]

TARGET = "internet_rtt_ms"


# ==========================================
# 2. LOAD EXPERIMENTAL DATA
# ==========================================

files = sorted(EXPERIMENT_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        "No experimental datasets found."
    )

df = pd.concat(
    [
        pd.read_csv(
            file,
            dtype={"experiment_id": str}
        )
        for file in files
    ],
    ignore_index=True
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

df = df.sort_values(
    ["experiment_id", "timestamp"]
).reset_index(drop=True)

print("\n===== DATASET INFORMATION =====")

print(f"Total measurements: {len(df)}")

print(
    f"Total experiments: "
    f"{df['experiment_id'].nunique()}"
)

print(df["condition"].value_counts())


# ==========================================
# 3. SPLIT INDEPENDENT EXPERIMENTS
# ==========================================

experiment_ids = sorted(
    df["experiment_id"].unique()
)

if len(experiment_ids) < 6:
    raise ValueError(
        "At least six experiments are required."
    )

# Identify normal experiments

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

# Identify experiments by condition

def get_experiment_id(condition):

    ids = sorted(
        df.loc[
            df["condition"] == condition,
            "experiment_id"
        ].unique()
    )

    if not ids:
        raise ValueError(
            f"Missing experiment: {condition}"
        )

    return ids[0]


high_traffic_id = get_experiment_id(
    "high_traffic"
)

weak_signal_id = get_experiment_id(
    "weak_signal"
)

interruption_id = get_experiment_id(
    "interruption"
)

recovery_id = get_experiment_id(
    "recovery"
)


# Training: three independent experiments

train_ids = [
    normal_ids[0],
    high_traffic_id,
    weak_signal_id
]

# Validation: recovery experiment

validation_ids = [
    recovery_id
]

# Testing: independent normal and interruption runs

test_ids = [
    normal_ids[1],
    interruption_id
]


# Verify that datasets do not overlap

assert not set(train_ids) & set(validation_ids)
assert not set(train_ids) & set(test_ids)
assert not set(validation_ids) & set(test_ids)


# Create datasets

train = df[
    df["experiment_id"].isin(train_ids)
].copy()

validation = df[
    df["experiment_id"].isin(validation_ids)
].copy()

test = df[
    df["experiment_id"].isin(test_ids)
].copy()


# Display dataset information

print("\n===== DATASET SPLIT =====")

print(f"Training measurements: {len(train)}")

print(f"Validation measurements: {len(validation)}")

print(f"Testing measurements: {len(test)}")

print("\nTraining conditions:")
print(train["condition"].value_counts())

print("\nValidation conditions:")
print(validation["condition"].value_counts())

print("\nTesting conditions:")
print(test["condition"].value_counts())

print("\nDataset splitting completed successfully!")


# ==========================================
# 4. HANDLE MISSING VALUES
# ==========================================

medians = train[FEATURES].median().fillna(0)

def prepare_inputs(data):

    return (
        data[FEATURES]
        .fillna(medians)
        .to_numpy(dtype=np.float32)
    )


# ==========================================
# 5. NORMALIZE FEATURES AND TARGET
# ==========================================

feature_scaler = StandardScaler()

feature_scaler.fit(
    prepare_inputs(train)
)

target_scaler = StandardScaler()

valid_targets = train[[TARGET]].dropna()

if valid_targets.empty:
    raise ValueError("No valid training targets.")

target_scaler.fit(
    valid_targets.to_numpy()
)


# ==========================================
# 6. CREATE TIME-SERIES SEQUENCES
# ==========================================

def create_sequences(data):

    X = []
    y = []
    metadata = []

    for experiment_id, group in data.groupby(
        "experiment_id",
        sort=False
    ):

        group = group.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        inputs = feature_scaler.transform(
            prepare_inputs(group)
        )

        targets = group[TARGET].to_numpy()

        for i in range(
            SEQUENCE_LENGTH,
            len(group)
        ):

            if not np.isfinite(targets[i]):
                continue

            sequence = inputs[
                i - SEQUENCE_LENGTH:i
            ]

            target = target_scaler.transform(
                [[targets[i]]]
            )[0, 0]

            history = targets[
                i - SEQUENCE_LENGTH:i
            ]

            valid_history = history[
                np.isfinite(history)
            ]

            if len(valid_history):

                baseline = valid_history[-1]

            else:

                baseline = medians[TARGET]

            X.append(sequence)
            y.append(target)

            metadata.append({
                "experiment_id": experiment_id,
                "timestamp": group.loc[i, "timestamp"],
                "condition": group.loc[i, "condition"],
                "sample_id": group.loc[i, "sample_id"],
                "actual_rtt_ms": targets[i],
                "baseline_rtt_ms": baseline
            })

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        pd.DataFrame(metadata)
    )


X_train, y_train, _ = create_sequences(train)

X_val, y_val, _ = create_sequences(validation)

X_test, y_test, test_metadata = create_sequences(test)

if min(len(X_train), len(X_val), len(X_test)) == 0:
    raise ValueError(
        "One dataset has no valid sequences."
    )

print("\n===== SEQUENCE SHAPES =====")

print(f"X_train: {X_train.shape}")
print(f"X_val:   {X_val.shape}")
print(f"X_test:  {X_test.shape}")


# ==========================================
# 7. CREATE PYTORCH DATASETS
# ==========================================

train_dataset = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train).unsqueeze(1)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

X_val_tensor = torch.tensor(
    X_val
).to(DEVICE)

y_val_tensor = torch.tensor(
    y_val
).unsqueeze(1).to(DEVICE)


# ==========================================
# 8. DEFINE LSTM MODEL
# ==========================================

class NetworkLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=len(FEATURES),
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.2)

        self.fc = nn.Linear(
            HIDDEN_SIZE,
            1
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        output = self.dropout(output)

        return self.fc(output)


model = NetworkLSTM().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\n===== LSTM ARCHITECTURE =====")

print(model)


# ==========================================
# 9. TRAIN THE MODEL
# ==========================================

train_losses = []
validation_losses = []

best_loss = float("inf")
best_state = None

print("\n===== MODEL TRAINING =====")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(X_batch)

        loss = criterion(
            predictions,
            y_batch
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * len(X_batch)
        )

    train_loss = (
        running_loss / len(train_dataset)
    )

    model.eval()

    with torch.no_grad():

        val_predictions = model(
            X_val_tensor
        )

        val_loss = criterion(
            val_predictions,
            y_val_tensor
        ).item()

    train_losses.append(train_loss)
    validation_losses.append(val_loss)

    if val_loss < best_loss:

        best_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Validation Loss: {val_loss:.6f}"
    )

if best_state is None:
    raise RuntimeError(
        "Training failed to produce a valid model."
    )

model.load_state_dict(best_state)

print("\nLSTM training completed!")


# ==========================================
# 10. PREDICT INDEPENDENT TEST DATA
# ==========================================

model.eval()

with torch.no_grad():

    predictions = model(
        torch.tensor(X_test).to(DEVICE)
    ).cpu().numpy()

predicted_rtt = target_scaler.inverse_transform(
    predictions
).flatten()

predicted_rtt = np.maximum(
    predicted_rtt,
    0
)

actual_rtt = test_metadata[
    "actual_rtt_ms"
].to_numpy()

baseline_rtt = test_metadata[
    "baseline_rtt_ms"
].to_numpy()

test_metadata["predicted_rtt_ms"] = predicted_rtt

test_metadata["absolute_error_ms"] = (
    np.abs(actual_rtt - predicted_rtt)
)


# ==========================================
# 11. EVALUATE MODEL PERFORMANCE
# ==========================================

def calculate_metrics(name, predicted):

    return {
        "model": name,

        "MAE_ms": mean_absolute_error(
            actual_rtt, predicted
        ),

        "RMSE_ms": np.sqrt(
            mean_squared_error(
                actual_rtt, predicted
            )
        ),

        "R2": r2_score(
            actual_rtt, predicted
        )
    }


metrics = pd.DataFrame([
    calculate_metrics(
        "LSTM",
        predicted_rtt
    ),

    calculate_metrics(
        "Persistence Baseline",
        baseline_rtt
    ),

    calculate_metrics(
        "Training Median Baseline",
        np.full(
            len(actual_rtt),
            medians[TARGET]
        )
    )
])

print("\n===== PREDICTION PERFORMANCE =====")

print(
    metrics.round(4).to_string(index=False)
)


# ==========================================
# 12. SAVE MODEL AND PREPROCESSING
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "hidden_size": HIDDEN_SIZE,
        "input_size": len(FEATURES),
        "sequence_length": SEQUENCE_LENGTH
    },
    MODELS_DIR / "network_lstm.pth"
)

joblib.dump(
    {
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "medians": medians,
        "features": FEATURES
    },
    MODELS_DIR / "lstm_preprocessing.joblib"
)

test_metadata.to_csv(
    PROCESSED_DIR / "lstm_predictions.csv",
    index=False
)

metrics.to_csv(
    RESULTS_DIR / "lstm_metrics.csv",
    index=False
)

pd.DataFrame({
    "epoch": range(1, EPOCHS + 1),
    "training_loss": train_losses,
    "validation_loss": validation_losses
}).to_csv(
    RESULTS_DIR / "lstm_training_history.csv",
    index=False
)


# ==========================================
# 13. GRAPH 1: TRAINING HISTORY
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    label="Training loss"
)

plt.plot(
    range(1, EPOCHS + 1),
    validation_losses,
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Normalized Mean Squared Error")
plt.title("LSTM Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "lstm_training_loss.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. GRAPH 2: ACTUAL VS PREDICTED RTT
# ==========================================

plt.figure(figsize=(15, 6))

# Plot one independent experiment.
# Avoid connecting separate experimental runs.

first_id = test_metadata["experiment_id"].iloc[0]

plot_data = test_metadata[
    test_metadata["experiment_id"] == first_id
].head(200)

plt.plot(
    plot_data["sample_id"],
    plot_data["actual_rtt_ms"],
    label="Actual RTT",
    color="blue",
    alpha=0.7
)

plt.plot(
    plot_data["sample_id"],
    plot_data["predicted_rtt_ms"],
    label="LSTM Prediction",
    color="red",
    linewidth=2
)

plt.xlabel("Measurement Index")
plt.ylabel("RTT (ms)")
plt.title("Actual vs Predicted Network Latency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "lstm_latency_prediction.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. GRAPH 3: MODEL COMPARISON
# ==========================================

metrics.set_index("model")[
    ["MAE_ms", "RMSE_ms"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.ylabel("Prediction Error (ms)")
plt.title("LSTM vs Forecasting Baselines")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "lstm_model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. GRAPH 4: PREDICTION ERROR
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(
    actual_rtt - predicted_rtt,
    bins=30,
    color="steelblue",
    edgecolor="black"
)

plt.xlabel("Prediction Residual (ms)")
plt.ylabel("Frequency")
plt.title("LSTM Prediction Error Distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "lstm_error_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. COMPLETION MESSAGE
# ==========================================

print("\n========================================")

print("LSTM prediction completed successfully!")

print(f"Training sequences: {len(X_train)}")
print(f"Validation sequences: {len(X_val)}")
print(f"Testing sequences: {len(X_test)}")

print(f"Models saved in: {MODELS_DIR}")
print(f"Results saved in: {RESULTS_DIR}")

print("========================================")
