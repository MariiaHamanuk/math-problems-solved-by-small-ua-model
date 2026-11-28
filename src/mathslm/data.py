import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(os.environ.get("MATHSLM_DATA", Path(__file__).resolve().parents[2] / "data"))


def load(name):
    return pd.read_csv(DATA / f"{name}.csv", dtype=str)


def split_train_val():
    df = load("train")
    fit, val = train_test_split(df, test_size=0.2, random_state=42, stratify=df.skill)
    return fit.reset_index(drop=True), val.reset_index(drop=True)
