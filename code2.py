import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score


# -------------------------------------------------------------
# 1. Neuro-Fuzzy TSK Sub-Network (1 Feature -> 1 Contribution)
# -------------------------------------------------------------
class FuzzyFeatureNet(nn.Module):
    def __init__(self, num_rules=5):
        super().__init__()
        self.num_rules = num_rules

        # Learnable Gaussian Membership parameters
        init_centers = torch.linspace(-2.0, 2.0, num_rules).unsqueeze(0)
        self.centers = nn.Parameter(init_centers)
        self.log_sigmas = nn.Parameter(torch.zeros(1, num_rules))
        self.rule_consequents = nn.Parameter(torch.zeros(1, num_rules))

    def forward(self, x):
        sigmas = torch.exp(self.log_sigmas) + 1e-4
        diff = (x - self.centers) / sigmas
        memberships = torch.exp(-0.5 * (diff ** 2))

        # Normalized firing strength
        firing_strengths = memberships / (torch.sum(memberships, dim=1, keepdim=True) + 1e-8)
        # Defuzzified scalar contribution
        f_i = torch.sum(firing_strengths * self.rule_consequents, dim=1, keepdim=True)
        return f_i


# -------------------------------------------------------------
# 2. Additive Container for All Features
# -------------------------------------------------------------
class FuzzyNAM(nn.Module):
    def __init__(self, num_features=30, num_rules=5):
        super().__init__()
        self.subnets = nn.ModuleList([
            FuzzyFeatureNet(num_rules=num_rules) for _ in range(num_features)
        ])
        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feature_outputs = []
        for i, net in enumerate(self.subnets):
            xi = x[:, i:i + 1]
            feature_outputs.append(net(xi))

        # Stack to shape: (batch_size, num_features)
        stacked = torch.cat(feature_outputs, dim=1)
        # Additive sum: y = beta_0 + sum(f_i(x_i))
        logits = torch.sum(stacked, dim=1, keepdim=True) + self.global_bias
        return logits, stacked


# -------------------------------------------------------------
# 3. Load & Preprocess All 30 Features
# -------------------------------------------------------------
print("Loading Kaggle creditcard.csv...")
df = pd.read_csv("creditcard.csv")

# Standardize Time and Amount (V1-V28 are already PCA transformed)
scaler = StandardScaler()
df['Time'] = scaler.fit_transform(df[['Time']])
df['Amount'] = scaler.fit_transform(df[['Amount']])

feature_names = [col for col in df.columns if col != 'Class']
X = df[feature_names].values
y = df['Class'].values

print(f"Total features utilized: {len(feature_names)}")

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
# 4. Model Training
# -------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FuzzyNAM(num_features=len(feature_names), num_rules=5).to(device)

# Weight positive class due to severe class imbalance
pos_weight = torch.tensor([(len(y_train) - sum(y_train)) / sum(y_train)]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
output_penalty_coef = 1e-4

print("Training Fuzzy NAM on all 30 features...")
model.train()
for epoch in range(100):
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
# 5. Global & Transaction-Level Contribution Explanation Function
# -------------------------------------------------------------
def explain_transaction(model, sample_tensor, feature_names, top_k=8):
    """
    Computes exact log-odds contribution and relative percentage for each feature.
    """
    model.eval()
    with torch.no_grad():
        sample_tensor = sample_tensor.to(device)
        if sample_tensor.ndim == 1:
            sample_tensor = sample_tensor.unsqueeze(0)

        logit, contributions = model(sample_tensor)
        prob = torch.sigmoid(logit).item()
        base_bias = model.global_bias.item()

        contribs = contributions.squeeze(0).cpu().numpy()
        abs_contribs = np.abs(contribs)
        total_abs_impact = np.sum(abs_contribs) + 1e-8
        percentages = (abs_contribs / total_abs_impact) * 100.0

    # Build report dataframe
    df_contrib = pd.DataFrame({
        'Feature': feature_names,
        'Contribution (Log-Odds)': contribs,
        'Percentage (%)': percentages
    }).sort_values(by='Percentage (%)', ascending=False).reset_index(drop=True)

    print("\n" + "=" * 60)
    print(f"TRANSACTION PREDICTION ANALYSIS")
    print(f"Predicted Fraud Probability : {prob * 100:.2f}%")
    print(f"Baseline Bias (beta_0)      : {base_bias:+.4f}")
    print(f"Sum of Feature Contributions: {np.sum(contribs):+.4f}")
    print(f"Net Logit                   : {logit.item():+.4f}")
    print("=" * 60)
    print(f"Top {top_k} Features by Impact:")
    print(df_contrib.head(top_k).to_string(index=False, formatters={
        'Contribution (Log-Odds)': '{:+.4f}'.format,
        'Percentage (%)': '{:.2f}%'.format
    }))
    print("=" * 60)
    return df_contrib


# -------------------------------------------------------------
# 6. Test on an Actual Fraudulent Transaction
# -------------------------------------------------------------
fraud_indices = np.where(y_test == 1)[0]
sample_idx = fraud_indices[0]
sample_x = torch.tensor(X_test[sample_idx], dtype=torch.float32)

explain_transaction(model, sample_x, feature_names, top_k=10)