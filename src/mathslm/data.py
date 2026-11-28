import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def data_dir():
    if "MATHSLM_DATA" in os.environ:
        return Path(os.environ["MATHSLM_DATA"])
    hits = list(Path("/kaggle/input").rglob("sample_submission.csv"))
    return hits[0].parent if hits else Path(__file__).resolve().parents[2] / "data"


def load(name):
    return pd.read_csv(data_dir() / f"{name}.csv", dtype=str)


def split_train_val():
    df = load("train")
    fit, val = train_test_split(df, test_size=0.2, random_state=42, stratify=df.skill)
    return fit.reset_index(drop=True), val.reset_index(drop=True)
