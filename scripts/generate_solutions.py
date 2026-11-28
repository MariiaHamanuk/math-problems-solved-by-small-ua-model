import argparse
import sys
from pathlib import Path

sys.path.insert(0, "src")

import pandas as pd

from mathslm.data import split_train_val
from mathslm.llm import ChatLLM
from mathslm.prompts import build_messages
from mathslm.solve import predict

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--source", default="fit")
ap.add_argument("--families", default="pot,cot")
ap.add_argument("--n", type=int, default=4)
args = ap.parse_args()

fit, val = split_train_val()
df = fit if args.source == "fit" else pd.read_csv(args.source, dtype=str)
df = df[~df.statement.isin(val.statement)]
llm = ChatLLM(args.model)

recs = []
for fam in args.families.split(","):
    outs = llm.generate([build_messages(r.statement, fam, r.skill) for r in df.itertuples()],
                        n=args.n, temperature=0.7, max_tokens=512 if fam == "pot" else 1024)
    rows = df.loc[df.index.repeat(args.n)].assign(family=fam, response=[t.strip() for o in outs for t in o])
    rows["pred"] = predict(rows.response.tolist(), rows.statement.tolist(), fam)
    rows["correct"] = rows.pred == rows.answer
    print(fam, rows.groupby("id").correct.any().mean())
    recs.append(rows.drop_duplicates(["id", "response"]))

res = pd.concat(recs)[["id", "skill", "statement", "answer", "family", "response", "pred", "correct"]]
source = "fit" if args.source == "fit" else Path(args.source).stem
res.assign(source=source).to_json(f"outputs/solutions/{Path(llm.name).name}__{source}.jsonl",
                                  orient="records", lines=True, force_ascii=False)
