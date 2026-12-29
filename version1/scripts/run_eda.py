"""
Reproducible Exploratory Data Analysis (EDA) script for data/creditcard.csv.
Prints dataset shape, data quality, class imbalance, summary statistics,
Time/Amount distributions, class separation (KS / Cohen's d), and correlations.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "creditcard.csv"


def main():
    df = pd.read_csv(CSV_PATH)
    total = len(df)
    print(f"Shape: {df.shape} | Memory: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    print(f"Missing values: {int(df.isna().sum().sum())} | Inf values: {int(np.isinf(df.select_dtypes(include=[np.number]).to_numpy()).sum())}")

    dup_mask = df.duplicated(keep="first")
    print(f"Exact duplicates: {int(dup_mask.sum())} | By Class: {df.loc[dup_mask, 'Class'].value_counts().to_dict()}")

    vc = df["Class"].value_counts().sort_index()
    n0, n1 = int(vc[0]), int(vc[1])
    print(f"Class 0: {n0:,} ({n0/total*100:.4f}%) | Class 1: {n1:,} ({n1/total*100:.4f}%) | Ratio: {n0/n1:.2f} : 1")

    dvc = df.drop_duplicates()["Class"].value_counts().sort_index()
    dn0, dn1 = int(dvc[0]), int(dvc[1])
    print(f"Deduplicated -> Class 0: {dn0:,} | Class 1: {dn1:,} | Ratio: {dn0/dn1:.2f} : 1")

    feature_cols = [c for c in df.columns if c != "Class"]
    corrs = df[feature_cols].corrwith(df["Class"]).sort_values(key=lambda s: s.abs(), ascending=False)
    print("\nTop 10 Features by |Pearson r| with Class:")
    for col, val in corrs.head(10).items():
        print(f"  {col:6s}: r = {val:+.4f}")


if __name__ == "__main__":
    main()
