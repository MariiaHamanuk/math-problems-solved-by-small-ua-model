import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

import matplotlib.pyplot as plt
import pandas as pd

from mathslm.data import split_train_val

_, val = split_train_val()
typical = val.set_index("id").typical_errors.map(lambda s: {str(e["value"]): e["id"] for e in json.loads(s)})

runs = {p.stem: pd.read_json(p, lines=True, dtype=False) for p in sorted(Path("outputs/runs").glob("*.jsonl"))}
for r in runs.values():
    r["correct"] = r.pred == r.answer

acc = pd.Series({k: r.correct.mean() for k, r in runs.items()})
acc.index = pd.MultiIndex.from_tuples([k.split("__") for k in acc.index])
print(acc.unstack(0).round(4).to_string())

skill = pd.DataFrame({k: r.groupby("skill").correct.mean() for k, r in runs.items()})
skill.round(3).to_csv("outputs/accuracy_per_skill.csv")

best = acc.idxmax()
err = runs["__".join(best)].query("not correct").copy()
err["error"] = [typical[i].get(p, "no_answer" if pd.isna(p) else "other") for i, p in zip(err.id, err.pred)]
err[["skill", "statement", "answer", "pred", "error"]].to_csv("outputs/errors_best.csv", index=False)
print(best, len(err), "errors")
print(err.error.value_counts().head(10).to_string())

fig, ax = plt.subplots(figsize=(0.8 * skill.shape[1] + 4, 9))
ax.imshow(skill, vmin=0.5, vmax=1, aspect="auto")
ax.set_yticks(range(len(skill)), skill.index, fontsize=8)
ax.set_xticks(range(skill.shape[1]), skill.columns, rotation=60, ha="right", fontsize=7)
fig.tight_layout()
fig.savefig("outputs/per_skill.png", dpi=150)
