import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt


# -------------------------------------------------------------
# 1. Neuro-Fuzzy Sub-Network (1D Input -> 1D Contribution)
# -------------------------------------------------------------
class FuzzyFeatureNet(nn.Module):
    def __init__(self, num_rules=5):
        super().__init__()
        self.num_rules = num_rules

        # Learnable Gaussian parameters: centers (c) and widths (sigma)
        init_centers = torch.linspace(-2.0, 2.0, num_rules).unsqueeze(0)
        self.centers = nn.Parameter(init_centers)
        self.log_sigmas = nn.Parameter(torch.zeros(1, num_rules))

        # Consequent rule outputs (a_k)
        self.rule_consequents = nn.Parameter(torch.zeros(1, num_rules))

    def forward(self, x):
        sigmas = torch.exp(self.log_sigmas) + 1e-4
        diff = (x - self.centers) / sigmas
        memberships = torch.exp(-0.5 * (diff ** 2))

        # Normalized firing strengths (TSK zero-order)
        firing_strengths = memberships / (torch.sum(memberships, dim=1, keepdim=True) + 1e-8)
        f_i = torch.sum(firing_strengths * self.rule_consequents, dim=1, keepdim=True)
        return f_i, memberships


# -------------------------------------------------------------
# 2. Additive Container for 5 Features
# -------------------------------------------------------------
class FuzzyNAM5(nn.Module):
    def __init__(self, num_rules=5):
        super().__init__()
        # Exactly 5 feature sub-networks
        self.subnets = nn.ModuleList([
            FuzzyFeatureNet(num_rules=num_rules) for _ in range(5)
        ])
        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feature_outputs = []
        for i, net in enumerate(self.subnets):
            xi = x[:, i:i + 1]
            f_i, _ = net(xi)
            feature_outputs.append(f_i)

        stacked = torch.cat(feature_outputs, dim=1)
        # Sum of 5 sub-network contributions + baseline bias
        logits = torch.sum(stacked, dim=1, keepdim=True) + self.global_bias
        return logits, stacked


# -------------------------------------------------------------
# 3. Load & Filter to Exactly 5 Features
# -------------------------------------------------------------
print("Loading Kaggle creditcard.csv...")
df = pd.read_csv("creditcard.csv")

# Select 5 specific features
selected_features = ['Amount', 'V17', 'V14', 'V12', 'V10']

# Standardize Amount (V-components are already normalized)
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])

X = df[selected_features].values
y = df['Class'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                  torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)),
    batch_size=1024,
    shuffle=True
)

# -------------------------------------------------------------
# 4. Training
# -------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FuzzyNAM5(num_rules=5).to(device)

pos_weight = torch.tensor([(len(y_train) - sum(y_train)) / sum(y_train)]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
output_penalty_coef = 1e-4

print("Training 5-Feature Fuzzy NAM...")
model.train()
for epoch in range(10):
    total_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()

        logits, feat_outs = model(bx)
        bce = criterion(logits, by)
        output_penalty = torch.mean(feat_outs ** 2)
        loss = bce + output_penalty_coef * output_penalty

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)

    print(f"Epoch {epoch + 1:02d} | Loss: {total_loss / len(X_train):.4f}")

# -------------------------------------------------------------
# 5. Evaluate Performance
# -------------------------------------------------------------
model.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    test_logits, _ = model(X_test_t)
    test_probs = torch.sigmoid(test_logits).cpu().numpy().ravel()

print(f"\nTest ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}")
print(f"Test PR-AUC (AUPRC): {average_precision_score(y_test, test_probs):.4f}")

# -------------------------------------------------------------
# 6. Plot the 5 Learned Shape & Fuzzy Membership Functions
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
grid = np.linspace(-3.0, 3.0, 300).reshape(-1, 1)
grid_tensor = torch.tensor(grid, dtype=torch.float32).to(device)

with torch.no_grad():
    for i, name in enumerate(selected_features):
        subnet = model.subnets[i]
        f_i, memberships = subnet(grid_tensor)

        f_vals = f_i.cpu().numpy().ravel()
        mem_vals = memberships.cpu().numpy()

        ax = axes[i]
        ax.plot(grid, f_vals, color="crimson", linewidth=2.5, label="Risk Contribution")

        ax2 = ax.twinx()
        for r in range(subnet.num_rules):
            ax2.plot(grid, mem_vals[:, r], linestyle="--", alpha=0.35)
        ax2.set_ylabel("Fuzzy $\mu$")
        ax2.set_ylim(0, 1.05)

        ax.set_title(f"Impact: {name}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Log-Odds Impact")
        ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("5_feature_fuzzy_nam.png", dpi=150)
print("Plots saved to '5_feature_fuzzy_nam.png'")