from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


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
        self.feature_nets = nn.ModuleList(
            [FeatureNet(hidden_units) for _ in range(num_features)]
        )
        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        outputs = [
            net(x[:, i:i + 1]) for i, net in enumerate(self.feature_nets)
        ]
        feature_outputs = torch.cat(outputs, dim=1)
        logits = feature_outputs.sum(dim=1, keepdim=True) + self.global_bias
        return logits, feature_outputs


SCRIPT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = SCRIPT_DIR / "nam_fraud_complete_checkpoint.pth"

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"\nCheckpoint not found:\n{CHECKPOINT_PATH}\n\n"
        "Place this script in the same outputs folder as "
        "nam_fraud_complete_checkpoint.pth."
    )

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
features = list(checkpoint["feature_columns"])
threshold = float(checkpoint["threshold"])
mean = checkpoint["scaler_mean"].cpu().numpy()
scale = checkpoint["scaler_scale"].cpu().numpy()

model = NAM(
    num_features=len(features),
    hidden_units=int(checkpoint["hidden_units"]),
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nNAM CREDIT-CARD FRAUD DETECTOR")
print("-" * 42)
print(f"Enter exactly {len(features)} numeric values.")
print("Both spaces and commas are accepted as separators.")
print("Use the feature order printed below.")
print("Do NOT enter the Class label.")
print("\nFeature order:")
print(" ".join(features))
print("\nPaste all values on ONE line, then press Enter.")

while True:
    line = input("\nTransaction values (or type 'q' to quit): ").strip()

    if line.lower() in {"q", "quit", "exit"}:
        print("Exiting fraud detector.")
        break

    # Accept comma-separated, space-separated, or mixed separators.
    parts = line.replace(",", " ").split()

    if len(parts) != len(features):
        print(
            f"Input error: received {len(parts)} values; "
            f"the model requires exactly {len(features)}."
        )
        print("Separate values with spaces or commas and try again.")
        continue

    try:
        values = np.asarray([float(value) for value in parts], dtype=np.float32)
    except ValueError:
        print("Input error: all values must be numeric.")
        continue

    if not np.isfinite(values).all():
        print("Input error: values cannot be NaN or infinity.")
        continue

    scaled_values = ((values - mean) / scale).astype(np.float32)
    with torch.no_grad():
        x = torch.tensor(
            scaled_values, dtype=torch.float32, device=device
        ).reshape(1, -1)
        logits, _ = model(x)
        probability = float(torch.sigmoid(logits).item())

    is_fraud = probability >= threshold

    print("\nRESULT")
    print("-" * 42)
    print(f"Fraud probability: {probability:.2%}")
    print(f"Decision threshold: {threshold:.2f}")
    print(f"TRUE/FALSE: {str(is_fraud).upper()}")
    print(
        "Meaning:",
        "FRAUD / POTENTIAL FRAUD" if is_fraud else "LIKELY LEGITIMATE",
    )
    print("-" * 42)

