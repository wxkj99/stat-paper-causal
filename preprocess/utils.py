"""Shared utility functions for OHIE and Criteo preprocessing."""

import json
import numpy as np
import pandas as pd


def save_metadata(filepath, metadata):
    """Save metadata dict to JSON."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)


def stratified_sample(df, group_cols, n, seed=42):
    """Stratified sampling preserving proportions across group_cols."""
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["_rand"] = rng.uniform(size=len(df))
    df = df.sort_values("_rand").reset_index(drop=True)

    # Compute per-group fractional counts
    group_sizes = df.groupby(group_cols, observed=False).size()
    total = len(df)
    samples_per_group = (group_sizes * n / total).astype(int)

    # Ensure total = n by adjusting using integer positions
    arr = samples_per_group.values.copy()
    diff = n - int(arr.sum())
    if diff != 0:
        order = np.argsort(-arr) if diff > 0 else np.argsort(arr)
        for i in range(abs(diff)):
            arr[order[i]] += 1 if diff > 0 else -1

    result = []
    for (key, count) in zip(group_sizes.index, arr):
        if count <= 0:
            continue
        if not isinstance(key, tuple):
            key = (key,)
        mask = pd.Series(True, index=df.index)
        for col, val in zip(group_cols, key):
            mask &= (df[col] == val)
        chunk = df.loc[mask].head(count)
        result.append(chunk)

    return pd.concat(result, ignore_index=True)
