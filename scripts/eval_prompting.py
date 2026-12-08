import argparse
import sys
from pathlib import Path

sys.path.insert(0, "src")

import pandas as pd

from mathslm.data import split_train_val
from mathslm.llm import MODELS, ChatLLM
from mathslm.prompts import DemoPool
from mathslm.solve import STRATEGIES, run_strategy, with_fallback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--strategies", default="zs_direct,zs_cot,zs_plan,zs_pot,fs_cot,fs_pot,sc_pot")
ap.add_argument("--tag")
args = ap.parse_args()

_, val = split_train_val()
demos = DemoPool("outputs/demos.jsonl")
tag = args.tag or Path(MODELS.get(args.model, args.model)).name
llm = None


def run(s):
    global llm
    path = Path(f"outputs/runs/{tag}__{s}.jsonl")
    if path.exists():
        return pd.read_json(path, lines=True, dtype=False)
    llm = llm or ChatLLM(args.model)
    res = run_strategy(llm, val, demos=demos, **STRATEGIES[s])
    res.to_json(path, orient="records", lines=True, force_ascii=False)
    return res


runs = {s: run(s) for s in args.strategies.split(",")}
for p, b in [("sc_pot", "fs_cot"), ("zs_pot", "zs_cot"), ("sc_pot0", "zs_cot")]:
    if p in runs and b in runs:
        runs[f"{p}+{b}"] = with_fallback(runs[p], runs[b])

for name, res in runs.items():
    res.to_json(f"outputs/runs/{tag}__{name}.jsonl", orient="records", lines=True, force_ascii=False)
print(pd.Series({k: v.correct.mean() for k, v in runs.items()}).round(4).to_string())
