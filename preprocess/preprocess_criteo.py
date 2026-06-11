"""
Preprocess Criteo Uplift v2.1 dataset for CATE experiments.

Aligns with:
- Paper 2 (Zhou et al., Direct Heterogeneous Causal Learning, Section Evaluation)
  Y = conversion, C = visit (paper's original mapping)
- Paper 1 framework: Y = conversion, C = exposure
- Additional: synthetic heterogeneous cost, constant cost baseline

Output: processed/criteo/
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "criteo-uplift-v2.1.csv"
INPUT_GZ = PROJECT_ROOT / "criteo-research-uplift-v2.1.csv.gz"
OUT_DIR = PROJECT_ROOT / "processed" / "criteo"
SEED = 42

# Subsample sizes
SIZES = {"small": 100_000, "medium": 1_000_000, "large": 5_000_000}


def load_data():
    """Load Criteo data, preferring gz for speed."""
    if INPUT_GZ.exists():
        print(f"Loading from {INPUT_GZ}...")
        df = pd.read_csv(INPUT_GZ)
    elif INPUT_CSV.exists():
        print(f"Loading from {INPUT_CSV}...")
        df = pd.read_csv(INPUT_CSV)
    else:
        raise FileNotFoundError(
            "Could not find Criteo raw data under the project root. "
            "Expected one of: "
            f"{INPUT_GZ.relative_to(PROJECT_ROOT).as_posix()} or "
            f"{INPUT_CSV.relative_to(PROJECT_ROOT).as_posix()}"
        )
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def generate_synthetic_cost(df):
    """Generate heterogeneous synthetic cost from features.

    Cost = sigmoid(a^T X + noise) scaled to [0.1, 5.0].
    This creates meaningful cost heterogeneity correlated with features.
    """
    feature_cols = [f"f{i}" for i in range(12)]
    X = df[feature_cols].values

    rng = np.random.RandomState(SEED)

    # Random coefficients (different from CATE coefficients in general)
    a = rng.randn(12) * 0.5
    linear = X @ a + rng.normal(0, 0.3, size=len(X))
    # Sigmoid scaled to [0.1, 5.0]
    cost = 1.0 / (1.0 + np.exp(-linear))
    cost = 0.1 + cost * 4.9

    return cost


def subsample(df, n):
    """Stratified subsample by treatment x conversion."""
    from utils import stratified_sample
    return stratified_sample(df, ["treatment", "conversion"], n, seed=SEED)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load
    df = load_data()

    # Step 2: Check missing values
    print(f"Missing values:\n{df.isnull().sum()}")

    # Step 3: Generate cost variables
    print("\nGenerating cost variables...")
    df["cost_visit"] = df["visit"]           # Paper 2 original
    df["cost_exposure"] = df["exposure"]     # Paper 1 alternative
    df["cost_synthetic"] = generate_synthetic_cost(df)  # synthetic heterogeneous
    df["cost_constant"] = 1.0                 # baseline (CATE only)

    # Step 4: Add row_id
    df = df.reset_index(drop=True)
    df["row_id"] = df.index

    # Step 5: Report statistics
    print(f"\n=== Full dataset statistics ({len(df)} rows) ===")
    print(f"  P(treatment=1) = {df['treatment'].mean():.4f}")
    print(f"  P(conversion=1) = {df['conversion'].mean():.6f}")
    print(f"  P(visit=1) = {df['visit'].mean():.6f}")
    print(f"  P(exposure=1) = {df['exposure'].mean():.6f}")
    print(f"  ATE conversion: {df.groupby('treatment')['conversion'].mean().diff().iloc[-1]:.6f}")
    print(f"  ATE visit: {df.groupby('treatment')['visit'].mean().diff().iloc[-1]:.6f}")
    print(f"  Synthetic cost: mean={df['cost_synthetic'].mean():.3f}, std={df['cost_synthetic'].std():.3f}")

    # Step 6: Train/test split (70/30, Paper 2 style) then subsample
    feature_cols = [f"f{i}" for i in range(12)]
    other_cols = ["row_id", "treatment", "conversion", "visit", "exposure",
                   "cost_visit", "cost_exposure", "cost_synthetic", "cost_constant"]
    all_cols = feature_cols + other_cols

    # Split full dataset first, then subsample each split
    rng = np.random.RandomState(SEED)
    shuffle_idx = rng.permutation(len(df))
    n_test = int(len(df) * 0.3)
    test_idx = shuffle_idx[:n_test]
    train_idx = shuffle_idx[n_test:]

    df_full_train = df.iloc[train_idx][all_cols].copy()
    df_full_test = df.iloc[test_idx][all_cols].copy()
    df_full_train["split"] = "train"
    df_full_test["split"] = "test"

    # Step 7: Subsample and save
    metadata_all = {"description": "Criteo Uplift v2.1 preprocessed for CATE experiments"}

    for size_name, n in SIZES.items():
        print(f"\n--- Subsample: {size_name} ({n:,}) ---")
        train_sub = subsample(df_full_train, int(n * 0.7))
        test_sub = subsample(df_full_test, int(n * 0.3))

        # Verify proportions
        for label, sub in [("train", train_sub), ("test", test_sub)]:
            print(f"  {label}: {len(sub)} rows")
            print(f"    P(treatment=1) = {sub['treatment'].mean():.4f}")
            print(f"    P(conversion=1) = {sub['conversion'].mean():.6f}")
            ate_conv = sub.groupby("treatment")["conversion"].mean().diff().iloc[-1]
            print(f"    ATE conversion = {ate_conv:.6f}")

        combined = pd.concat([train_sub, test_sub], ignore_index=True)
        out_path = OUT_DIR / f"criteo_{size_name}.csv"
        combined.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")

        metadata_all[size_name] = {
            "n_rows": len(combined),
            "n_train": len(train_sub),
            "n_test": len(test_sub),
            "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        }

    # Step 8: Save metadata
    metadata_all["columns"] = all_cols + ["split"]
    metadata_all["column_descriptions"] = {
        "treatment": "Binary treatment (1=treated, 0=control)",
        "conversion": "Binary conversion outcome (Y for all papers)",
        "visit": "Binary visit outcome (C for Paper 2)",
        "exposure": "Binary exposure indicator (C alternative for Paper 1)",
        "cost_synthetic": "Synthetic heterogeneous cost from sigmoid(a^T X + noise)",
        "cost_constant": "Constant cost = 1 (baseline, reduces to CATE)",
        "cost_visit": "Alias for visit column (Paper 2 cost)",
        "f0-f11": "Anonymized continuous features (covariates X)",
    }
    metadata_all["paper2_config"] = {
        "Y": "conversion",
        "C": "visit (cost_visit)",
        "train_test_split": "70/30 random",
        "evaluation_metrics": ["AUUC", "AUCC", "MT-AUCC"],
    }
    metadata_all["paper1_config"] = {
        "Y": "conversion",
        "C": "exposure or cost_synthetic",
    }
    metadata_all["configs_available"] = {
        "paper2_original": {"Y": "conversion", "C": "visit"},
        "paper1_exposure": {"Y": "conversion", "C": "exposure"},
        "synthetic_cost": {"Y": "conversion", "C": "cost_synthetic"},
        "no_cost_baseline": {"Y": "conversion", "C": "cost_constant"},
    }

    with open(OUT_DIR / "criteo_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_all, f, indent=2, ensure_ascii=False)
    print("\nSaved metadata.")


if __name__ == "__main__":
    main()
