import argparse
import sys
from pathlib import Path

sys.path.insert(0, "src")

import pandas as pd

from mathslm.data import load
from mathslm.llm import ChatLLM
from mathslm.prompts import DemoPool
from mathslm.solve import STRATEGIES, run_strategy, with_fallback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--strategy", default="sc_pot")
ap.add_argument("--fallback", default="fs_cot")
ap.add_argument("--out", default="outputs/submission.csv")
ap.add_argument("--chunk", type=int, default=128)
args = ap.parse_args()

test = load("test")
demos = DemoPool("outputs/demos.jsonl")
llm = ChatLLM(args.model)
tag = Path(llm.name).name
Path("outputs/test").mkdir(parents=True, exist_ok=True)


def run(df, s):
    parts = []
    for i in range(0, len(df), args.chunk):
        path = Path(f"outputs/test/{tag}__{s}__{len(df)}_{i}.jsonl")
        if not path.exists():
            run_strategy(llm, df[i:i + args.chunk], demos=demos, **STRATEGIES[s]).to_json(
                path, orient="records", lines=True, force_ascii=False)
        parts.append(pd.read_json(path, lines=True, dtype=False))
    return pd.concat(parts, ignore_index=True)


res = run(test, args.strategy)
miss = test[test.id.isin(res[res.pred.isna()].id)].reset_index(drop=True)
if len(miss):
    res = with_fallback(res, run(miss, args.fallback))

sub = load("sample_submission")[["id"]]
sub["answer"] = sub.id.map(res.set_index("id").pred).fillna("0")
sub.to_csv(args.out, index=False)
print(res.pred.isna().sum(), "empty")
