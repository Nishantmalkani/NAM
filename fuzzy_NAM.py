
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
    classification_report,
    roc_auc_score,
    average_precision_score,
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
LEARNING_RATE = 0.01
NUM_RULES = 5
OUTPUT_PENALTY_COEF = 1e-4
THRESHOLD = 0.50

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# ============================================================
# 2. LOAD DATASET: ALL 30 INPUT FEATURES
# ============================================================

print("\nLoading dataset...")
df = pd.read_csv(CSV_PATH)

if "Class" not in df.columns:
    raise ValueError("Dataset must contain a 'Class' target column.")

if df["Class"].isna().any():
    raise ValueError("Target column 'Class' contains missing values.")

# Remove rows with missing or infinite values in input columns.
feature_columns = [col for col in df.columns if col != "Class"]

df[feature_columns] = df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

df = df.dropna(subset=feature_columns + ["Class"]).copy()

X = df[feature_columns].astype(np.float32)
y = df["Class"].astype(np.int64)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Class must contain binary labels 0 and 1.")

if y.nunique() != 2:
    raise ValueError("Dataset must contain both classes.")

print("Dataset shape:", df.shape)
print("Number of input features:", len(feature_columns))
print("Features:", feature_columns)
print("\nClass distribution:")
print(y.value_counts().sort_index())
print(f"Fraud rate: {y.mean() * 100:.4f}%")


# ============================================================
# 3. TRAIN/TEST SPLIT
# Split BEFORE fitting the scaler to avoid data leakage.
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=SEED,
)

# Fit scaler on training data only.
# Scale every input feature, including Amount and Time.
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)

print("\nTraining samples:", len(X_train_scaled))
print("Testing samples:", len(X_test_scaled))


# ============================================================
# 4. PYTORCH DATA LOADERS
# ============================================================

train_dataset = TensorDataset(
    torch.tensor(X_train_scaled, dtype=torch.float32),
    torch.tensor(y_train.to_numpy(), dtype=torch.float32).unsqueeze(1),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
).to(device)


# ============================================================
# 5. FUZZY FEATURE NETWORK
# One numerical feature -> one contribution to the logit.
# Uses Gaussian membership functions and zero-order TSK rules.
# ============================================================

class FuzzyFeatureNet(nn.Module):
    def __init__(self, num_rules=5):
        super().__init__()

        self.num_rules = num_rules

        # Learnable Gaussian centers and widths.
        initial_centers = torch.linspace(
            -2.0, 2.0, num_rules
        ).reshape(1, num_rules)

        self.centers = nn.Parameter(initial_centers.clone())
        self.log_sigmas = nn.Parameter(
            torch.zeros(1, num_rules)
        )

        # One learnable consequent per fuzzy rule.
        self.rule_consequents = nn.Parameter(
            torch.zeros(1, num_rules)
        )

    def forward(self, x):
        # Keep Gaussian widths positive.
        sigmas = torch.exp(
            torch.clamp(self.log_sigmas, min=-5.0, max=3.0)
        ) + 1e-4

        diff = (x - self.centers) / sigmas

        # Gaussian membership degrees.
        memberships = torch.exp(-0.5 * diff.square())

        # Normalize rule firing strengths.
        firing_strengths = memberships / (
            memberships.sum(dim=1, keepdim=True) + 1e-8
        )

        # Weighted sum of rule consequents.
        contribution = (
            firing_strengths * self.rule_consequents
        ).sum(dim=1, keepdim=True)

        return contribution, memberships


# ============================================================
# 6. FUZZY NAM: SUPPORTS ANY NUMBER OF INPUT FEATURES
# ============================================================

class FuzzyNAM(nn.Module):
    def __init__(self, num_features, num_rules=5):
        super().__init__()

        self.subnets = nn.ModuleList([
            FuzzyFeatureNet(num_rules=num_rules)
            for _ in range(num_features)
        ])

        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        contributions = []

        for i, subnet in enumerate(self.subnets):
            # Each subnet receives exactly one feature.
            xi = x[:, i:i + 1]

            contribution, _ = subnet(xi)
            contributions.append(contribution)

        # Shape: [batch_size, num_features]
        feature_outputs = torch.cat(contributions, dim=1)

        # Additive logit.
        logits = (
            feature_outputs.sum(dim=1, keepdim=True)
            + self.global_bias
        )

        return logits, feature_outputs


# ============================================================
# 7. INITIALIZE MODEL AND LOSS
# ============================================================

num_features = X_train_scaled.shape[1]

model = FuzzyNAM(
    num_features=num_features,
    num_rules=NUM_RULES,
).to(device)

# Compensate for class imbalance using training labels only.
positive_count = int((y_train == 1).sum())
negative_count = int((y_train == 0).sum())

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

print("\nModel initialized.")
print("Number of feature subnetworks:", len(model.subnets))
print("Fuzzy rules per feature:", NUM_RULES)
print("Total Gaussian membership functions:", num_features * NUM_RULES)
print("Positive class weight:", pos_weight.item())


# ============================================================
# 8. TRAINING LOOP
# ============================================================

history = []

print("\nTraining Fuzzy NAM...")

for epoch in range(EPOCHS):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        logits, feature_outputs = model(batch_x)

        bce_loss = criterion(logits, batch_y)

        # Regularize feature contribution magnitudes.
        output_penalty = feature_outputs.square().mean()

        loss = (
            bce_loss
            + OUTPUT_PENALTY_COEF * output_penalty
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_x)
        total_samples += len(batch_x)

    epoch_loss = total_loss / total_samples
    history.append(epoch_loss)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"| Loss: {epoch_loss:.6f}"
    )


# ============================================================
# 9. EVALUATION
# ============================================================

model.eval()

with torch.no_grad():
    test_logits, test_feature_outputs = model(X_test_tensor)

    test_probs = torch.sigmoid(
        test_logits
    ).cpu().numpy().ravel()

    test_contributions = (
        test_feature_outputs.cpu().numpy()
    )

roc_auc = roc_auc_score(y_test, test_probs)
pr_auc = average_precision_score(y_test, test_probs)

predictions = (test_probs >= THRESHOLD).astype(int)

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"ROC-AUC: {roc_auc:.6f}")
print(f"PR-AUC / Average Precision: {pr_auc:.6f}")
print(f"Decision threshold: {THRESHOLD:.2f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        zero_division=0,
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


# ============================================================
# 10. PLOT TRAINING LOSS
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Fuzzy NAM Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fuzzy_nam_training_loss.png", dpi=150)
plt.show()


# ============================================================
# 11. PLOT ROC AND PRECISION-RECALL CURVES
# ============================================================

fpr, tpr, _ = roc_curve(y_test, test_probs)
precision, recall, _ = precision_recall_curve(y_test, test_probs)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], linestyle="--")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    recall, precision,
    label=f"Average Precision = {pr_auc:.4f}"
)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curve")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fuzzy_nam_evaluation_curves.png", dpi=150)
plt.show()


# ============================================================
# 12. CONFUSION MATRIX PLOT
# ============================================================

cm = confusion_matrix(y_test, predictions, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"],
)

disp.plot(values_format="d")
plt.title("Fuzzy NAM Confusion Matrix")
plt.tight_layout()
plt.savefig("fuzzy_nam_confusion_matrix.png", dpi=150)
plt.show()


# ============================================================
# 13. PLOT ALL 30 FEATURE CONTRIBUTIONS AND MEMBERSHIPS
# Contributions are in logit/log-odds units.
# ============================================================

num_cols = 3
num_rows = int(np.ceil(num_features / num_cols))

fig, axes = plt.subplots(
    num_rows,
    num_cols,
    figsize=(15, 4 * num_rows),
)

axes = np.array(axes).reshape(-1)

# Use a common grid in standardized feature units.
grid = np.linspace(-4.0, 4.0, 400).reshape(-1, 1)

grid_tensor = torch.tensor(
    grid, dtype=torch.float32, device=device
)

with torch.no_grad():
    for i, name in enumerate(feature_columns):
        subnet = model.subnets[i]

        contribution, memberships = subnet(grid_tensor)

        contribution_values = (
            contribution.cpu().numpy().ravel()
        )
        membership_values = memberships.cpu().numpy()

        ax = axes[i]

        # Feature contribution.
        ax.plot(
            grid.ravel(),
            contribution_values,
            linewidth=2,
            label="Feature contribution",
        )

        ax.set_xlabel(f"{name} (standardized)")
        ax.set_ylabel("Contribution to logit")
        ax.set_title(f"Feature: {name}")
        ax.grid(alpha=0.25)

        # Fuzzy membership degrees on secondary axis.
        ax2 = ax.twinx()

        for rule_idx in range(NUM_RULES):
            ax2.plot(
                grid.ravel(),
                membership_values[:, rule_idx],
                linestyle="--",
                alpha=0.45,
            )

        ax2.set_ylabel("Membership degree")
        ax2.set_ylim(0, 1.05)

    # Hide unused axes if feature count isn't divisible by 3.
    for j in range(num_features, len(axes)):
        axes[j].set_visible(False)

plt.tight_layout()
plt.savefig("fuzzy_nam_all_feature_shapes.png", dpi=150)
plt.show()


# ============================================================
# 14. FEATURE CONTRIBUTION SUMMARY
# ============================================================

# Mean absolute contribution is a descriptive ranking,
# not a causal feature importance measure.
importance = np.mean(np.abs(test_contributions), axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_Absolute_Logit_Contribution": importance,
}).sort_values(
    "Mean_Absolute_Logit_Contribution",
    ascending=False,
)

print("\nFeature contribution ranking:")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    "fuzzy_nam_feature_contributions.csv",
    index=False,
)

# ============================================================
# 15. SAVE MODEL AND PREPROCESSOR PARAMETERS
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "feature_columns": feature_columns,
        "num_features": num_features,
        "num_rules": NUM_RULES,
        "threshold": THRESHOLD,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    },
    "fuzzy_nam_fraud_model.pth",
)

print("\nSaved model: fuzzy_nam_fraud_model.pth")
print("Saved plots:")
print("- fuzzy_nam_training_loss.png")
print("- fuzzy_nam_evaluation_curves.png")
print("- fuzzy_nam_confusion_matrix.png")
print("- fuzzy_nam_all_feature_shapes.png")
print("- fuzzy_nam_feature_contributions.csv")
