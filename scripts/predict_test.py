import argparse
import sys

sys.path.insert(0, "src")

from mathslm.data import load
from mathslm.llm import ChatLLM
from mathslm.prompts import DemoPool
from mathslm.solve import STRATEGIES, run_strategy, with_fallback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--strategy", default="sc_pot")
ap.add_argument("--fallback", default="fs_cot")
ap.add_argument("--out", default="outputs/submission.csv")
args = ap.parse_args()

test = load("test")
demos = DemoPool("outputs/demos.jsonl")
llm = ChatLLM(args.model)
res = run_strategy(llm, test, demos=demos, **STRATEGIES[args.strategy])
miss = test[res.pred.isna()]
if len(miss):
    res = with_fallback(res, run_strategy(llm, miss, demos=demos, **STRATEGIES[args.fallback]))

sub = load("sample_submission")[["id"]]
sub["answer"] = sub.id.map(res.set_index("id").pred).fillna("0")
sub.to_csv(args.out, index=False)
print(res.pred.isna().sum(), "empty")
