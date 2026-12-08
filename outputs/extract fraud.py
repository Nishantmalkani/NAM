"""
Extract labeled fraudulent transactions from the Kaggle creditcard.csv dataset.

Expected layout:
NAM/
├── creditcard.csv
└── outputs/
    ├── nam_fraud_system.py
    └── extract_fraud.py

Run:
    python "/Users/nishant/PycharmProjects/NAM/outputs/extract fraud.py"
"""
from pathlib import Path
import sys
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASET_FILE = PROJECT_DIR / "creditcard_compl.csv"
OUTPUT_FILE = SCRIPT_DIR / "fraudulent_transactions.csv"


def main():
    print(f"Looking for dataset at:\n{DATASET_FILE}\n")

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATASET_FILE}\n"
            "Put the Kaggle creditcard.csv file in your NAM project root."
        )

    df = pd.read_csv(DATASET_FILE, encoding="utf-8-sig")

    # Normalize header whitespace/BOM/case to handle minor header formatting differences.
    original_columns = list(df.columns)
    normalized = {
        str(col).replace("\ufeff", "").strip().lower(): col
        for col in original_columns
    }

    print(f"Loaded dataset shape: {df.shape}")
    print(f"Columns found: {original_columns}\n")

    class_column = normalized.get("class")
    if class_column is None:
        print("ERROR: No 'Class' column was found in this CSV.")
        print("The Kaggle creditcardfraud dataset should have a column named 'Class'.")
        print("Check whether the script is reading the correct creditcard.csv file.")
        print("Expected columns include: Time, V1, V2, ... V28, Amount, Class")
        sys.exit(1)

    # Use the actual header column name, even if it had surrounding spaces/case differences.
    fraud_df = df[df[class_column].astype(str).str.strip().isin(["1", "1.0"])].copy()

    # If Class is numeric, the string conversion above still handles 1 and 1.0.
    if fraud_df.empty:
        # Try numeric comparison as a fallback.
        class_values = pd.to_numeric(df[class_column], errors="coerce")
        fraud_df = df[class_values == 1].copy()

    fraud_df.to_csv(OUTPUT_FILE, index=False)

    class_values = pd.to_numeric(df[class_column], errors="coerce")
    fraud_count = int((class_values == 1).sum())
    legitimate_count = int((class_values == 0).sum())

    print("FRAUD DATA EXTRACTION COMPLETE")
    print("-" * 42)
    print(f"Total transactions:       {len(df):,}")
    print(f"Fraudulent transactions:  {fraud_count:,}")
    print(f"Legitimate transactions:  {legitimate_count:,}")
    print(f"Saved output to:\n{OUTPUT_FILE}")

    if fraud_count == 0:
        print(
            "\nWARNING: No rows have Class=1. Confirm this is the original "
            "Kaggle labeled dataset, not an unlabeled transaction file."
        )
    else:
        print("\nFirst 5 fraudulent rows:")
        print(fraud_df.head().to_string(index=False))


if __name__ == "__main__":
    main()
