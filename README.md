# NAM — Credit Card Fraud Detection with Neural Additive Models

An interpretable credit card fraud detection system built with PyTorch using a **Neural Additive Model (NAM)**. Each input feature is modeled by an independent neural network whose scalar log-odds contributions are summed additively, enabling transparent feature-level interpretability alongside strong fraud detection performance.

---

## Architecture

Implemented in [`outputs/nam_fraud_system.py`](outputs/nam_fraud_system.py) and [`outputs/manual_test.py`](outputs/manual_test.py):

- **Per-feature network (`FeatureNet`)**: 4-layer MLP (`1 → 64 → 64 → 32 → 1`) with `ReLU` activations.
- **Additive aggregation (`NAM`)**:
  $$\text{logit}(x) = \beta_0 + \sum_{i=1}^{d} f_i(x_i)$$
  where $\beta_0$ is a learnable global bias and $f_i(x_i)$ is the log-odds contribution of feature $i$.
- **Class imbalance handling**: `BCEWithLogitsLoss(pos_weight=negative_count / positive_count)` computed strictly from the training split.
- **Regularization**: Adam optimizer (`lr=0.001`, `weight_decay=1e-5`) plus an $L_2$ output penalty (`OUTPUT_PENALTY_COEF = 1e-4`) on feature contributions.
- **Data split & scaling**: Stratified 80/20 train/test split (`SEED = 42`) with `StandardScaler` fit on the training split only.

---

## Repository Structure

```text
NAM/
├── README.md
├── .gitignore
├── .gitattributes                         # Git LFS tracking for large CSV datasets
├── creditcard.csv                         # Unlabeled transaction features (Time, V1–V28, Amount) [Git LFS]
├── creditcard_compl.csv                   # Full labeled Kaggle dataset including Class (0/1) [Git LFS]
└── outputs/
    ├── nam_fraud_system.py                # Main resumable training, evaluation & batch inference script
    ├── manual_test.py                     # Interactive CLI scorer using the saved checkpoint
    ├── extract fraud.py                   # Extracts Class=1 rows from creditcard_compl.csv
    ├── nam_fraud_complete_checkpoint.pth  # Saved NAM weights, optimizer state, scaler stats & metadata
    ├── nam_training_history.csv           # Training loss history (epochs 1–20)
    ├── nam_feature_contributions.csv      # Features ranked by mean absolute log-odds contribution
    ├── fraudulent_transactions.csv        # Extracted fraudulent transactions
    ├── nam_training_loss.png              # Training loss curve
    ├── nam_confusion_matrix.png           # Test set confusion matrix plot
    └── nam_all_feature_shapes.png         # Learned 1D shape functions for all 30 features
```

---

## Requirements

- Python 3.x
- `numpy`
- `pandas`
- `torch`
- `scikit-learn`
- `matplotlib`
- [Git LFS](https://git-lfs.com/) (required to pull `creditcard.csv` and `creditcard_compl.csv`)

Install Python dependencies:

```bash
pip install numpy pandas torch scikit-learn matplotlib
```

If cloning with Git LFS:

```bash
git lfs install
git lfs pull
```

---

## Dataset Note

The repository includes two dataset files tracked via Git LFS:
- `creditcard_compl.csv` — contains all 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`).
- `creditcard.csv` — contains the 30 feature columns (`Time`, `V1`–`V28`, `Amount`) without `Class`.

[`outputs/nam_fraud_system.py`](outputs/nam_fraud_system.py) reads `creditcard.csv` by default and expects a `Class` column. To train from scratch, either update `CSV_PATH` to point to `creditcard_compl.csv` or provide a labeled `creditcard.csv` containing the `Class` column.

---

## Usage

### 1. Resumable NAM Training, Evaluation & Batch Inference
[`outputs/nam_fraud_system.py`](outputs/nam_fraud_system.py) resumes from `outputs/nam_fraud_complete_checkpoint.pth` if present, evaluates on the stratified test split, saves diagnostic plots to `outputs/`, and scores `new_transactions.csv` (if placed in the project root) into `outputs/fraud_predictions.csv`:

```bash
python outputs/nam_fraud_system.py
```

### 2. Interactive Single-Transaction Scoring
[`outputs/manual_test.py`](outputs/manual_test.py) loads `outputs/nam_fraud_complete_checkpoint.pth` (supports CUDA, Apple MPS, or CPU) and lets you paste 30 space- or comma-separated feature values (`Time V1 ... V28 Amount`, without `Class`) to get a fraud probability and binary decision:

```bash
python outputs/manual_test.py
```

### 3. Extract Labeled Fraudulent Transactions
[`outputs/extract fraud.py`](outputs/extract%20fraud.py) reads `creditcard_compl.csv` and writes all `Class = 1` rows to `outputs/fraudulent_transactions.csv`:

```bash
python "outputs/extract fraud.py"
```

---

## Saved Outputs & Diagnostics

- **Top contributing features** (by mean absolute log-odds contribution in [`outputs/nam_feature_contributions.csv`](outputs/nam_feature_contributions.csv)): `V4` (`2.38`), `V14` (`0.99`), `V7` (`0.95`), `V18` (`0.91`), and `Time` (`0.89`).
- **Visualizations** saved in `outputs/`:
  - `nam_training_loss.png` — training loss across 20 epochs
  - `nam_confusion_matrix.png` — confusion matrix on the 20% stratified test split
  - `nam_all_feature_shapes.png` — learned additive contribution curves across $[-4, 4]$ standardized units for all 30 features
