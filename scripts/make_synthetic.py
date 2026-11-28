import sys

sys.path.insert(0, "src")

import pandas as pd

from mathslm.data import load, split_train_val
from mathslm.synth import generate

WEAK = ["N-ADD-MULTI", "N-SUB-MULTI", "N-MUL-MULTI", "D-ADD", "D-SUB", "D-MUL10", "N-ROUND", "F-REDUCE", "F-MIXED"]

_, val = split_train_val()
rows = generate(150, seed=2026, weights=dict.fromkeys(WEAK, 2), exclude=set(val.statement) | set(load("test").statement))
pd.DataFrame(rows).to_csv("outputs/synthetic.csv", index=False)
print(len(rows))
