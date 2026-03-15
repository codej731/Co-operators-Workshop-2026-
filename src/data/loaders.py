import os

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def load_train():
    """Load the training loss cost dataset (with driver_risk_tier if present)."""
    return pd.read_csv(os.path.join(DATA_DIR, "LC_train.csv"))


def load_test():
    """Load the test loss cost dataset (with driver_risk_tier if present)."""
    return pd.read_csv(os.path.join(DATA_DIR, "LC_test.csv"))


def load_telematics():
    """Load and concatenate all three telematics parquet files."""
    parts = [
        pd.read_parquet(os.path.join(DATA_DIR, f"dataset_part_{i}.parquet"))
        for i in range(1, 4)
    ]
    return pd.concat(parts, ignore_index=True)
