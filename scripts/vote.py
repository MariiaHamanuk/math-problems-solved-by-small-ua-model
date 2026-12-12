"""Ensemble of saved greedy runs + self-consistency on uncertain problems.

Every answer still comes from a model program. Code only decides where to spend more samples:
a problem is resampled when the runs disagree, a run gave no answer, a program uses //
in a problem that does not ask for a quotient or remainder and the result would change with true
division (the result of the rewritten program is used only as this signal, never as the answer),
or the answer is non-integer although the statement has only integers and no division sign.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")

import pandas as pd

from mathslm.answers import format_value
from mathslm.data import load, split_train_val
from mathslm.executor import REM, extract_code, run_programs, true_division
from mathslm.solve import STRATEGIES, run_strategy

NOT_INT = re.compile(r"\d\s*[,/:]\s*\d")

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--runs", nargs="+", required=True, help="tag__strategy, best run first (wins ties)")
ap.add_argument("--model", help="model for self-consistency; without it only the vote is computed")
ap.add_argument("--strategy", default="sc_pot0")
ap.add_argument("--tag", default="ensemble")
ap.add_argument("--out", default="outputs/submission_vote.csv")
args = ap.parse_args()


def load_run(spec):
    if args.split == "val":
        files = [p for p in [Path(f"outputs/runs/{spec}.jsonl")] if p.exists()]
    else:
        files = sorted(Path("outputs/test").glob(f"{spec}__*.jsonl"))
    if not files:
        print("missing, skipped:", spec)
        return None
    df = pd.concat(pd.read_json(f, lines=True, dtype=False) for f in files).drop_duplicates("id").set_index("id")
    df["code"] = df.outputs.map(lambda o: extract_code(o[0]) if isinstance(o, list) and o else None)
    df["pred"] = df.pred.map(lambda p: None if pd.isna(p) else str(p))
    return df


def int_div(run):
    """Ids where a // b changes the result in a problem that asks for no quotient or remainder."""
    st = base.statement.reindex(run.index).fillna("")
    sus = run[run.code.fillna("").str.contains("//", regex=False) & ~st.str.contains(REM, case=False)]
    alt = run_programs([true_division(c) for c in sus.code])
    return {i for i, a, p in zip(sus.index, alt, sus.pred) if a is not None and format_value(a, st[i]) != p}


base = split_train_val()[1] if args.split == "val" else load("test")
base = base.set_index("id")
runs = {s: r for s in args.runs if (r := load_run(s)) is not None}
assert runs, "no runs found"
preds = pd.DataFrame({s: r.pred.reindex(base.index) for s, r in runs.items()})

reasons = pd.DataFrame(index=base.index)
# a run may cover only part of the ids (e.g. a fallback run on empty answers): missing ids are not votes
empty = set().union(*(r.index[r.pred.isna()] for r in runs.values()))
reasons["disagree"] = (preds.nunique(axis=1) > 1) | preds.isna().all(axis=1)
reasons["empty"] = base.index.isin(empty)
reasons["int_div"] = base.index.isin(set().union(*(int_div(r) for r in runs.values())))
reasons["not_int"] = [any(p and not p.lstrip("-").isdigit() for p in preds.loc[i].dropna()) and not NOT_INT.search(base.statement[i])
                      for i in base.index]
flag = reasons.any(axis=1)
print(f"{len(runs)} runs, {flag.sum()} of {len(base)} flagged:", reasons.sum().to_dict())

samples = pd.Series([[]] * len(base), index=base.index, dtype=object)
if args.model and flag.any():
    from mathslm.llm import ChatLLM
    cache = Path(f"outputs/sc/{args.split}__{Path(args.model).name}__{args.strategy}.jsonl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_json(cache, lines=True, dtype=False) if cache.exists() else pd.DataFrame(columns=["id", "samples"])
    todo = base.loc[flag & ~base.index.isin(done.id)].reset_index()
    if len(todo):
        new = run_strategy(ChatLLM(args.model), todo.drop(columns="answer", errors="ignore"), **STRATEGIES[args.strategy])
        done = pd.concat([done, new[["id", "samples"]]], ignore_index=True)
        done.to_json(cache, orient="records", lines=True, force_ascii=False)
    samples.update(done.set_index("id").samples)


def decide(i):
    first = preds.loc[i].dropna()
    if not flag[i]:
        return first.iloc[0]
    votes = Counter(list(first) + [s for s in samples[i] if s])
    return votes.most_common(1)[0][0] if votes else "0"


final = pd.Series([decide(i) for i in base.index], index=base.index).fillna("0")
first = preds.bfill(axis=1).iloc[:, 0]

if args.split == "val":
    ans = base.answer
    for s in preds:
        print(f"{s:45s} {(preds[s] == ans).mean():.4f}")
    print(f"{'vote + SC on flagged':45s} {(final == ans).mean():.4f}")
    changed = final != first
    print(f"changed vs first run: {changed.sum()}, fixed {(changed & (final == ans)).sum()}, broken {(changed & (first == ans)).sum()}")
    out = base.reset_index().assign(pred=final.values, correct=(final == ans).values)
    out[["id", "skill", "statement", "answer", "pred", "correct"]].to_json(
        f"outputs/runs/{args.tag}__vote.jsonl", orient="records", lines=True, force_ascii=False)
else:
    changed = final != first
    print(f"changed vs first run: {changed.sum()}")
    print(pd.DataFrame({"statement": base.statement, "before": first, "after": final})[changed].to_string(max_colwidth=70))
    sub = load("sample_submission")[["id"]]
    sub["answer"] = sub.id.map(final).fillna("0")
    assert len(sub) == len(load("test")) and sub.answer.notna().all()
    sub.to_csv(args.out, index=False)
    print("saved", args.out)
