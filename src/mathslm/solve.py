from collections import Counter

from .answers import format_value, parse_answer
from .executor import extract_code, run_programs
from .prompts import build_messages

STRATEGIES = {
    "zs_direct": dict(prompt="direct", max_tokens=32),
    "zs_cot": dict(prompt="cot", max_tokens=768),
    "zs_plan": dict(prompt="plan", max_tokens=768),
    "zs_think": dict(prompt="think", max_tokens=768),
    "zs_pot": dict(prompt="pot", max_tokens=512),
    "fs_cot": dict(prompt="cot", k=3, max_tokens=768),
    "fs_pot": dict(prompt="pot", k=3, max_tokens=512),
    "sc_pot": dict(prompt="pot", k=3, n=8, temperature=0.7, max_tokens=512),
    "sc_pot0": dict(prompt="pot", n=8, temperature=0.7, max_tokens=512),
}


def predict(texts, statements, prompt):
    if prompt != "pot":
        return [parse_answer(t, s) for t, s in zip(texts, statements)]
    vals = run_programs([extract_code(t) for t in texts])
    return [None if v is None else format_value(v, s) for v, s in zip(vals, statements)]


def run_strategy(llm, df, prompt, k=0, n=1, temperature=0.0, max_tokens=1024, demos=None):
    convs = [build_messages(r.statement, prompt, r.skill, demos, k) for r in df.itertuples()]
    outs = llm.generate(convs, n=n, temperature=temperature, max_tokens=max_tokens)
    samples = predict([t for o in outs for t in o], [s for s in df.statement for _ in range(n)], prompt)
    samples = [samples[i * n:(i + 1) * n] for i in range(len(df))]
    votes = [Counter(a for a in s if a).most_common(1) for s in samples]
    res = df.assign(pred=[v[0][0] if v else None for v in votes], samples=samples, outputs=outs)
    if "answer" in df:
        res["correct"] = res.pred == res.answer
    return res


def with_fallback(res, backup):
    res = res.assign(pred=res.pred.fillna(res.id.map(backup.set_index("id").pred)))
    if "answer" in res:
        res["correct"] = res.pred == res.answer
    return res
