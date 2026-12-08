
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
CSV_PATH = "creditcard.csv"

TEST_SIZE = 0.20
BATCH_SIZE = 1024
EPOCHS = 20
LEARNING_RATE = 0.001
OUTPUT_PENALTY_COEF = 1e-4
THRESHOLD = 0.50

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
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(CSV_PATH)

if "Class" not in df.columns:
    raise ValueError("CSV must contain the 'Class' column.")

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
    raise ValueError("Expected both Class 0 and Class 1.")

print("\nDataset shape:", df.shape)
print("Input features:", len(feature_columns))
print("Features:", feature_columns)
print("\nClass distribution:")
print(y.value_counts().sort_index())
print(f"Fraud rate: {y.mean() * 100:.4f}%")


# ============================================================
# 3. TRAIN/TEST SPLIT AND STANDARDIZATION
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=SEED,
)

# Fit only on training data to prevent data leakage.
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

y_train_array = y_train.to_numpy()
y_test_array = y_test.to_numpy()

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
# 4. INDIVIDUAL FEATURE NETWORK
# Each network accepts ONE feature and returns ONE contribution.
# No fuzzy membership functions or fuzzy rules are used.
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


# ============================================================
# 5. NEURAL ADDITIVE MODEL
# ============================================================

class NAM(nn.Module):
    def __init__(self, num_features, hidden_units=64):
        super().__init__()

        self.num_features = num_features

        # One independent neural network per feature.
        self.feature_nets = nn.ModuleList([
            FeatureNet(hidden_units)
            for _ in range(num_features)
        ])

        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        contributions = []

        for i, feature_net in enumerate(self.feature_nets):
            # Pass only feature i to its network.
            xi = x[:, i:i + 1]

            fi = feature_net(xi)
            contributions.append(fi)

        # Shape: [batch_size, num_features]
        feature_outputs = torch.cat(
            contributions, dim=1
        )

        # Add all feature contributions.
        logits = (
            feature_outputs.sum(dim=1, keepdim=True)
            + self.global_bias
        )

        return logits, feature_outputs


# ============================================================
# 6. INITIALIZE MODEL AND LOSS
# ============================================================

num_features = X_train.shape[1]

model = NAM(
    num_features=num_features,
    hidden_units=64,
).to(device)

positive_count = int((y_train_array == 1).sum())
negative_count = int((y_train_array == 0).sum())

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device,
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5,
)

print("\nModel initialized")
print("Number of feature networks:", num_features)
print("Fuzzy logic:", "Not used")


# ============================================================
# 7. TRAINING
# ============================================================

history = []

for epoch in range(EPOCHS):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for bx, by in train_loader:
        bx = bx.to(device)
        by = by.to(device)

        optimizer.zero_grad()

        logits, feature_outputs = model(bx)

        bce_loss = criterion(logits, by)

        # Penalize excessively large feature contributions.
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

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"| Loss: {epoch_loss:.6f}"
    )


# ============================================================
# 8. EVALUATION
# ============================================================

model.eval()

X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
).to(device)

with torch.no_grad():
    test_logits, test_contributions = model(
        X_test_tensor
    )

    test_probs = torch.sigmoid(
        test_logits
    ).cpu().numpy().ravel()

    test_contributions = (
        test_contributions.cpu().numpy()
    )

predictions = (test_probs >= THRESHOLD).astype(int)

roc_auc = roc_auc_score(y_test_array, test_probs)
pr_auc = average_precision_score(y_test_array, test_probs)

print("\n" + "=" * 55)
print("NAM TEST RESULTS")
print("=" * 55)

print(f"ROC-AUC: {roc_auc:.6f}")
print(f"PR-AUC (Average Precision): {pr_auc:.6f}")
print(f"Threshold: {THRESHOLD}")

print("\nClassification Report:")
print(
    classification_report(
        y_test_array,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        zero_division=0,
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        y_test_array, predictions, labels=[0, 1]
    )
)


# ============================================================
# 9. TRAINING LOSS PLOT
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(
    range(1, EPOCHS + 1),
    history,
    marker="o",
)
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("NAM Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/nam_training_loss.png", dpi=150)
plt.show()


# ============================================================
# 10. ROC AND PRECISION-RECALL CURVES
# ============================================================

fpr, tpr, _ = roc_curve(y_test_array, test_probs)
precision, recall, _ = precision_recall_curve(
    y_test_array, test_probs
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], "--")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    recall, precision,
    label=f"Average Precision = {pr_auc:.4f}",
)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curve")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("nam_evaluation_curves.png", dpi=150)
plt.show()


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test_array, predictions, labels=[0, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"],
)

disp.plot(values_format="d")
plt.title("NAM Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/nam_confusion_matrix.png", dpi=150)
plt.show()


# ============================================================
# 12. PLOT ALL FEATURE CONTRIBUTIONS
# These are the learned NAM shape functions.
# ============================================================

num_cols = 3
num_rows = int(np.ceil(num_features / num_cols))

fig, axes = plt.subplots(
    num_rows,
    num_cols,
    figsize=(15, 4 * num_rows),
)

axes = np.asarray(axes).reshape(-1)

# Standardized feature-value range.
grid = np.linspace(-4, 4, 400).astype(np.float32)

with torch.no_grad():
    for i, feature_name in enumerate(feature_columns):
        feature_net = model.feature_nets[i]

        grid_tensor = torch.tensor(
            grid.reshape(-1, 1),
            dtype=torch.float32,
            device=device,
        )

        contribution = (
            feature_net(grid_tensor)
            .cpu()
            .numpy()
            .ravel()
        )

        axes[i].plot(
            grid,
            contribution,
            linewidth=2,
        )

        axes[i].axhline(0, linestyle="--", alpha=0.5)
        axes[i].set_title(feature_name)
        axes[i].set_xlabel(
            f"{feature_name} (standardized)"
        )
        axes[i].set_ylabel("Contribution to logit")
        axes[i].grid(alpha=0.3)

for i in range(num_features, len(axes)):
    axes[i].set_visible(False)

plt.tight_layout()
plt.savefig("nam_all_feature_shapes.png", dpi=150)
plt.show()


# ============================================================
# 13. FEATURE CONTRIBUTION RANKING
# Descriptive ranking, not causal importance.
# ============================================================

importance = np.mean(
    np.abs(test_contributions), axis=0
)

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_Absolute_Contribution": importance,
}).sort_values(
    "Mean_Absolute_Contribution",
    ascending=False,
)

print("\nFeature contribution ranking:")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    "nam_feature_contributions.csv",
    index=False,
)


# ============================================================
# 14. SAVE MODEL AND PREPROCESSOR
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "feature_columns": feature_columns,
        "num_features": num_features,
        "hidden_units": 64,
        "threshold": THRESHOLD,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    },
    "nam_fraud_model.pth",
)

print("\nModel saved: nam_fraud_model.pth")
print("Generated files:")
print("- nam_training_loss.png")
print("- nam_evaluation_curves.png")
print("- nam_confusion_matrix.png")
print("- nam_all_feature_shapes.png")
print("- nam_feature_contributions.csv")
