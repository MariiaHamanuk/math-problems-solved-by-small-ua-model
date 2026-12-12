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
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1)
args = ap.parse_args()

test = load("test").iloc[args.shard::args.shards].reset_index(drop=True)
demos = DemoPool("outputs/demos.jsonl")
llm = ChatLLM(args.model)
tag = Path(llm.name).name
out = Path("outputs/test")
out.mkdir(parents=True, exist_ok=True)


def run(df, s):
    parts = []
    for i in range(0, len(df), 128):
        path = out / f"{tag}__{s}__{args.shard}of{args.shards}_{len(df)}_{i}.jsonl"
        if not path.exists():
            run_strategy(llm, df[i:i + 128], demos=demos, **STRATEGIES[s]).to_json(
                path, orient="records", lines=True, force_ascii=False)
        parts.append(pd.read_json(path, lines=True, dtype=False))
    return pd.concat(parts, ignore_index=True)


res = run(test, args.strategy)
miss = test[test.id.isin(res[res.pred.isna()].id)].reset_index(drop=True)
if len(miss):
    res = with_fallback(res, run(miss, args.fallback))
res[["id", "pred"]].to_csv(out / f"{tag}__{args.strategy}__pred_{args.shard}of{args.shards}.csv", index=False)
print(res.pred.isna().sum(), "empty")

preds = sorted(out.glob(f"{tag}__{args.strategy}__pred_*of{args.shards}.csv"))
if len(preds) == args.shards:
    pred = pd.concat(pd.read_csv(p, dtype=str) for p in preds).set_index("id").pred
    sub = load("sample_submission")[["id"]]
    sub["answer"] = sub.id.map(pred).fillna("0")
    sub.to_csv(args.out, index=False)
    print("saved", args.out)
