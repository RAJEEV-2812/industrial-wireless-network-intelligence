
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_DIR = ROOT / "data/raw/experiments"
PROCESSED_DIR = ROOT / "data/processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

artifact = joblib.load(
    MODELS_DIR / "isolation_forest.joblib"
)

model = artifact["model"]
FEATURES = artifact["features"]
WINDOW_SIZE = artifact["window_size"]

print("\nIsolation Forest model loaded!")


# ==========================================
# 3. IDENTIFY PREVIOUS EXPERIMENTS
# ==========================================

previous = pd.read_csv(
    PROCESSED_DIR / "anomaly_predictions.csv",
    dtype={"experiment_id": str}
)

previous_ids = set(previous["experiment_id"])

print(f"Previous experiments: {len(previous_ids)}")


# ==========================================
# 4. LOAD INDEPENDENT TEST DATA
# ==========================================

datasets = []

for file in sorted(EXPERIMENT_DIR.glob("*.csv")):

    data = pd.read_csv(
        file,
        dtype={"experiment_id": str}
    )

    data = data[
        ~data["experiment_id"].isin(previous_ids)
    ]

    if not data.empty:
        datasets.append(data)
        print(f"Test dataset loaded: {file.name}")

if not datasets:
    raise ValueError(
        "No independent test experiments found."
    )

df = pd.concat(datasets, ignore_index=True)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

df = df.sort_values(
    ["experiment_id", "timestamp"]
).reset_index(drop=True)

print(f"\nRaw test samples: {len(df)}")


# ==========================================
# 5. FEATURE ENGINEERING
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

    return group.iloc[WINDOW_SIZE - 1:]


groups = []

for experiment_id, group in df.groupby(
    "experiment_id",
    sort=False
):

    groups.append(create_features(group))

df = pd.concat(groups, ignore_index=True)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

if df.empty:
    raise ValueError("No complete test windows.")


# ==========================================
# 6. ISOLATION FOREST PREDICTIONS
# ==========================================

X_test = df[FEATURES]

df["ml_prediction"] = (
    model.predict(X_test) == -1
).astype(int)

df["anomaly_score"] = (
    -model.decision_function(X_test)
)


# ==========================================
# 7. STATISTICAL BASELINE
# ==========================================

normal_training = previous[
    previous["condition"] == "normal"
]

gateway_threshold = (
    normal_training["gateway_rtt_ms"].mean()
    + 3 * normal_training["gateway_rtt_ms"].std()
)

internet_threshold = (
    normal_training["internet_rtt_ms"].mean()
    + 3 * normal_training["internet_rtt_ms"].std()
)

df["baseline_prediction"] = (
    (df["gateway_rtt_ms"] > gateway_threshold)
    | (df["internet_rtt_ms"] > internet_threshold)
    | (df["gateway_received"] == 0)
    | (df["internet_received"] == 0)
).astype(int)

print("\n===== BASELINE THRESHOLDS =====")

print(
    f"Gateway threshold: "
    f"{gateway_threshold:.2f} ms"
)

print(
    f"Internet threshold: "
    f"{internet_threshold:.2f} ms"
)


# ==========================================
# 8. PROVISIONAL REFERENCE LABELS
# ==========================================

df["reference_label"] = np.nan

# Successful probes during normal experiments
# are treated as provisional normal observations.

df.loc[
    (df["condition"] == "normal")
    & (df["gateway_received"] == 1)
    & (df["internet_received"] == 1),
    "reference_label"
] = 0

# Dual-target probe failures during interruption
# experiments are treated as proxy anomalies.

df.loc[
    (df["condition"] == "interruption")
    & (df["gateway_received"] == 0)
    & (df["internet_received"] == 0),
    "reference_label"
] = 1

evaluation = df.dropna(
    subset=["reference_label"]
).copy()

evaluation["reference_label"] = (
    evaluation["reference_label"].astype(int)
)


# ==========================================
# 9. DETECTION RATES BY CONDITION
# ==========================================

summary = df.groupby("condition").agg(
    samples=("ml_prediction", "size"),
    ml_detection_rate=("ml_prediction", "mean"),
    baseline_detection_rate=(
        "baseline_prediction", "mean"
    )
)

summary["ml_detection_rate"] *= 100
summary["baseline_detection_rate"] *= 100

print("\n===== DETECTION RATES BY CONDITION =====")

print(summary.round(2).to_string())

summary.to_csv(
    RESULTS_DIR / "evaluation_by_condition.csv"
)

df.to_csv(
    PROCESSED_DIR / "independent_test_predictions.csv",
    index=False
)


# ==========================================
# 10. DETECTION RATE VISUALIZATION
# ==========================================

summary[
    ["ml_detection_rate", "baseline_detection_rate"]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Isolation Forest vs Statistical Baseline")
plt.xlabel("Network Condition")
plt.ylabel("Detection Rate (%)")
plt.ylim(0, 100)
plt.xticks(rotation=25)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "detection_rate_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. VERIFY REFERENCE LABELS
# ==========================================

print("\n===== REFERENCE LABEL COUNTS =====")

print(evaluation["reference_label"].value_counts())

if evaluation["reference_label"].nunique() < 2:

    print(
        "\nInsufficient reference labels "
        "for classification metrics."
    )

    print(
        "Collect additional normal and "
        "interruption experiments."
    )

    raise SystemExit(0)


# ==========================================
# 12. EVALUATE BOTH MODELS
# ==========================================

y_true = evaluation["reference_label"]

methods = {
    "Isolation Forest": "ml_prediction",
    "Statistical Baseline": "baseline_prediction"
}

metrics = []

for name, column in methods.items():

    y_pred = evaluation[column]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    result = {
        "model": name,
        "accuracy": accuracy_score(
            y_true, y_pred
        ),
        "precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred,
            zero_division=0
        ),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp)
    }

    metrics.append(result)

    print(f"\n===== {name.upper()} =====")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Normal",
                "Probe Failure"
            ],
            zero_division=0
        )
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Normal",
            "Probe Failure"
        ]
    )

    display.plot(cmap="Blues")

    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()

    filename = (
        name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300
    )

    plt.close()


# ==========================================
# 13. SAVE PERFORMANCE METRICS
# ==========================================

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    RESULTS_DIR / "model_evaluation_metrics.csv",
    index=False
)

print("\n===== MODEL PERFORMANCE COMPARISON =====")

print(
    metrics_df.round(4).to_string(index=False)
)


# ==========================================
# 14. PERFORMANCE COMPARISON GRAPH
# ==========================================

metrics_df.set_index("model")[
    [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Machine Learning vs Statistical Baseline")
plt.ylabel("Metric Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. COMPLETION MESSAGE
# ==========================================

print("\n========================================")

print("Model evaluation completed successfully!")

print(f"Independent test samples: {len(df)}")

print(f"Reference-labeled samples: {len(evaluation)}")

print(f"Results saved in: {RESULTS_DIR}")

print("========================================")
