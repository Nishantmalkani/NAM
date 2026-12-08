import os
from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

# Resolve paths from this script, not from the terminal's working directory.
# Expected layout:
# NAM/
#   creditcard.csv
#   new_transactions.csv       (optional)
#   outputs/
#     nam_fraud_system.py
#     checkpoint/history/prediction files and plots

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = PROJECT_DIR / "creditcard.csv"
NEW_DATA_PATH = PROJECT_DIR / "new_transactions.csv"

CHECKPOINT_PATH = OUTPUT_DIR / "nam_fraud_complete_checkpoint.pth"
HISTORY_PATH = OUTPUT_DIR / "nam_training_history.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "fraud_predictions.csv"

TRAINING_PLOT_PATH = OUTPUT_DIR / "nam_training_loss.png"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "nam_confusion_matrix.png"

TEST_SIZE = 0.20
BATCH_SIZE = 1024
EPOCHS = 20                 # Total desired epochs
LEARNING_RATE = 0.001
OUTPUT_PENALTY_COEF = 1e-4
THRESHOLD = 0.50
HIDDEN_UNITS = 64

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 2. MODEL ARCHITECTURE: STANDARD NAM, NO FUZZY LOGIC
# ============================================================

class FeatureNet(nn.Module):
    def __init__(self, hidden_units=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1, hidden_units),
            nn.ReLU(),

            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),

            nn.Linear(hidden_units, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


class NAM(nn.Module):
    def __init__(self, num_features, hidden_units=64):
        super().__init__()

        self.feature_nets = nn.ModuleList([
            FeatureNet(hidden_units)
            for _ in range(num_features)
        ])

        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        contributions = []

        for i, net in enumerate(self.feature_nets):
            contributions.append(net(x[:, i:i + 1]))

        feature_outputs = torch.cat(contributions, dim=1)

        logits = (
            feature_outputs.sum(dim=1, keepdim=True)
            + self.global_bias
        )

        return logits, feature_outputs


# ============================================================
# 3. LOAD DATASET AND CREATE REPRODUCIBLE SPLIT
# ============================================================

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"{CSV_PATH} is required for training, resuming "
        "training, or evaluating the original test split."
    )

df = pd.read_csv(CSV_PATH)

if "Class" not in df.columns:
    raise ValueError("CSV must contain a 'Class' column.")

feature_columns = [
    col for col in df.columns if col != "Class"
]

df[feature_columns] = df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

df = df.dropna(
    subset=feature_columns + ["Class"]
).copy()

X = df[feature_columns].astype(np.float32)
y = df["Class"].astype(np.int64)

if set(y.unique()) != {0, 1}:
    raise ValueError("Class must contain both 0 and 1.")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=SEED,
)

y_train_array = y_train.to_numpy()
y_test_array = y_test.to_numpy()

print("\nDataset shape:", df.shape)
print("Input features:", len(feature_columns))
print("Training rows:", len(X_train_raw))
print("Testing rows:", len(X_test_raw))


# ============================================================
# 4. LOAD CHECKPOINT OR INITIALIZE A NEW MODEL
# ============================================================

model = NAM(
    num_features=len(feature_columns),
    hidden_units=HIDDEN_UNITS,
).to(device)

positive_count = int((y_train_array == 1).sum())
negative_count = int((y_train_array == 0).sum())

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device,
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5,
)

history = []
start_epoch = 0

if os.path.exists(CHECKPOINT_PATH):

    print("\nSaved checkpoint found. Loading...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    if checkpoint["feature_columns"] != list(feature_columns):
        raise ValueError(
            "Dataset feature columns differ from the checkpoint. "
            "Use the original dataset or start a new experiment."
        )

    if checkpoint["hidden_units"] != HIDDEN_UNITS:
        raise ValueError(
            "Hidden layer configuration differs from checkpoint."
        )

    model.load_state_dict(checkpoint["model_state_dict"])

    # Reuse the exact scaler fitted during original training.
    scaler_mean = checkpoint["scaler_mean"].cpu().numpy()
    scaler_scale = checkpoint["scaler_scale"].cpu().numpy()

    history = checkpoint["history"]
    start_epoch = checkpoint["completed_epochs"]

    if start_epoch < EPOCHS:
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    print("Checkpoint loaded.")
    print("Completed epochs:", start_epoch)

else:

    print("\nNo checkpoint found. Initializing new training run.")

    # Fit preprocessing only on the training split.
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    scaler_mean = scaler.mean_.copy()
    scaler_scale = scaler.scale_.copy()


# Apply the training-time scaler to both datasets.
X_train = (
    (X_train_raw.to_numpy() - scaler_mean) / scaler_scale
).astype(np.float32)

X_test = (
    (X_test_raw.to_numpy() - scaler_mean) / scaler_scale
).astype(np.float32)

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(
        y_train_array, dtype=torch.float32
    ).unsqueeze(1),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)


# ============================================================
# 5. SAVE CHECKPOINT FUNCTION
# ============================================================

def save_checkpoint(completed_epochs):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "completed_epochs": completed_epochs,
            "history": history,
            "feature_columns": list(feature_columns),
            "scaler_mean": torch.tensor(
                scaler_mean, dtype=torch.float32
            ),
            "scaler_scale": torch.tensor(
                scaler_scale, dtype=torch.float32
            ),
            "hidden_units": HIDDEN_UNITS,
            "threshold": THRESHOLD,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "output_penalty_coef": OUTPUT_PENALTY_COEF,
            "seed": SEED,
        },
        CHECKPOINT_PATH,
    )

    pd.DataFrame({
        "epoch": range(1, len(history) + 1),
        "training_loss": history,
    }).to_csv(HISTORY_PATH, index=False)


# ============================================================
# 6. TRAIN OR RESUME
# ============================================================

if start_epoch >= EPOCHS:

    print(
        f"\nModel already trained for {start_epoch} epochs. "
        "Skipping training."
    )

else:

    print(f"\nTraining from epoch {start_epoch + 1}...")

    for epoch in range(start_epoch, EPOCHS):

        model.train()
        total_loss = 0.0
        total_samples = 0

        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)

            optimizer.zero_grad()

            logits, feature_outputs = model(bx)

            bce_loss = criterion(logits, by)

            output_penalty = feature_outputs.square().mean()

            loss = (
                bce_loss
                + OUTPUT_PENALTY_COEF * output_penalty
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(bx)
            total_samples += len(bx)

        epoch_loss = total_loss / total_samples
        history.append(epoch_loss)

        # Save after every epoch, including optimizer state.
        save_checkpoint(epoch + 1)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Loss: {epoch_loss:.6f}"
        )

    print("\nTraining completed and checkpoint saved.")


# ============================================================
# 7. EVALUATE ON THE ORIGINAL TEST SPLIT
# ============================================================

model.eval()

X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
).to(device)

with torch.no_grad():
    test_logits, test_contributions = model(X_test_tensor)

    test_probs = torch.sigmoid(
        test_logits
    ).cpu().numpy().ravel()

predictions = (test_probs >= THRESHOLD).astype(int)

roc_auc = roc_auc_score(y_test_array, test_probs)
pr_auc = average_precision_score(y_test_array, test_probs)

print("\n" + "=" * 55)
print("ORIGINAL TEST SET RESULTS")
print("=" * 55)

print(f"ROC-AUC: {roc_auc:.6f}")
print(f"PR-AUC / Average Precision: {pr_auc:.6f}")
print(f"Threshold: {THRESHOLD}")

print("\nClassification report:")
print(
    classification_report(
        y_test_array,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        zero_division=0,
    )
)

print("Confusion matrix:")
print(confusion_matrix(y_test_array, predictions))


# ============================================================
# 8. SAVE TRAINING HISTORY PLOT
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(history) + 1),
    history,
    marker="o",
)
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("NAM Training History")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(TRAINING_PLOT_PATH, dpi=150)
plt.close()


# ============================================================
# 9. OPTIONAL: PLOT TEST CONFUSION MATRIX
# ============================================================

disp = ConfusionMatrixDisplay.from_predictions(
    y_test_array,
    predictions,
    labels=[0, 1],
    display_labels=["Legitimate", "Fraud"],
    values_format="d",
)

plt.title("NAM Test Confusion Matrix")
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
plt.close()


# ============================================================
# 10. PREDICT NEW TRANSACTIONS IF CSV EXISTS
# ============================================================

if os.path.exists(NEW_DATA_PATH):

    print(f"\nLoading new data: {NEW_DATA_PATH}")

    new_df = pd.read_csv(NEW_DATA_PATH)

    # Preserve optional labels for evaluation, but never feed
    # the target column into the model.
    true_labels = (
        new_df["Class"].copy()
        if "Class" in new_df.columns
        else None
    )

    X_new_df = new_df.drop(
        columns=["Class"], errors="ignore"
    )

    missing = [
        col for col in feature_columns
        if col not in X_new_df.columns
    ]

    if missing:
        raise ValueError(
            f"New data is missing required features: {missing}"
        )

    # Exact feature order used during training.
    X_new_df = X_new_df[feature_columns].copy()

    X_new_df = X_new_df.replace(
        [np.inf, -np.inf], np.nan
    )

    if X_new_df.isna().any().any():
        raise ValueError(
            "New data contains missing or infinite values. "
            "Clean the data before prediction."
        )

    X_new = X_new_df.astype(np.float32).to_numpy()

    # Use saved training scaler. Never fit on new data.
    X_new_scaled = (
        (X_new - scaler_mean) / scaler_scale
    ).astype(np.float32)

    X_new_tensor = torch.tensor(
        X_new_scaled,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        new_logits, new_contributions = model(X_new_tensor)

        new_probs = torch.sigmoid(
            new_logits
        ).cpu().numpy().ravel()

    new_predictions = (
        new_probs >= THRESHOLD
    ).astype(int)

    results = new_df.copy()

    results["Fraud_Probability"] = new_probs
    results["Predicted_Class"] = new_predictions
    results["Prediction_Label"] = np.where(
        new_predictions == 1,
        "Fraud",
        "Legitimate",
    )

    results.to_csv(PREDICTIONS_PATH, index=False)

    print("\nNew transaction predictions:")
    print(
        results[
            [
                "Fraud_Probability",
                "Predicted_Class",
                "Prediction_Label",
            ]
        ].head(10).to_string(index=False)
    )

    print(f"\nPredictions saved to {PREDICTIONS_PATH}")

    # Evaluate new data only if true Class labels are provided.
    if true_labels is not None:

        valid_labels = set(true_labels.dropna().unique())

        if valid_labels == {0, 1}:
            print("\nEvaluation on labelled new data:")
            print(
                classification_report(
                    true_labels.astype(int),
                    new_predictions,
                    labels=[0, 1],
                    target_names=["Legitimate", "Fraud"],
                    zero_division=0,
                )
            )

            print(
                "New data ROC-AUC:",
                roc_auc_score(true_labels.astype(int), new_probs),
            )

            print(
                "New data PR-AUC:",
                average_precision_score(
                    true_labels.astype(int), new_probs
                ),
            )

else:
    print(
        f"\nNo {NEW_DATA_PATH} found. "
        "Skipping new-data prediction."
    )


# ============================================================
# 11. FINAL OUTPUTS
# ============================================================

print("\n" + "=" * 55)
print("FILES")
print("=" * 55)

print("Checkpoint:", CHECKPOINT_PATH)
print("Training history:", HISTORY_PATH)
print("Training plot:", TRAINING_PLOT_PATH)
print("Confusion matrix:", CONFUSION_MATRIX_PATH)

if os.path.exists(PREDICTIONS_PATH):
    print("New predictions:", PREDICTIONS_PATH)
