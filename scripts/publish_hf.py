"""Fill MODEL_CARD.md with validation results and upload the LoRA adapter to Hugging Face."""
import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True, help="folder with adapter_model.safetensors")
ap.add_argument("--name", default="MamayLM-4B-uk-math-pot-lora")
ap.add_argument("--repo-url", default="https://github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model")
# counts printed by scripts/train_sft.py for the second training round
ap.add_argument("--n-fit", default="2,294")
ap.add_argument("--n-syn", default="5,399")
ap.add_argument("--n-total", default="7,693")
ap.add_argument("--rewritten", default="616 programs were rewritten, 589 still gave the reference answer and were kept.")
args = ap.parse_args()

ROWS = [  # (run file, description) shown in the card if the run exists
    ("MamayLM-Gemma-3-4B-IT-v1.0__zs_pot", "MamayLM base, zero-shot program-of-thought"),
    ("MamayLM-Gemma-3-4B-IT-v1.0__fs_pot", "MamayLM base, 3-shot program-of-thought"),
    ("MamayLM-Gemma-3-4B-IT-v1.0__sc_pot", "MamayLM base, 3-shot program-of-thought, 8 samples, majority vote"),
    ("mamay-pot-full__zs_pot", "first adapter (before the integer-division fix), zero-shot"),
    ("mamay-pot2-full__zs_pot", "**this adapter**, zero-shot, greedy"),
    ("mamay-pot2-full__fs_pot", "this adapter, 3-shot, greedy"),
    ("ensemble__vote", "ensemble of adapters + 8 samples on uncertain problems (`scripts/vote.py`)"),
]
lines = ["| Model / inference | Accuracy |", "|---|---|"]
for f, desc in ROWS:
    p = Path(f"outputs/runs/{f}.jsonl")
    if p.exists():
        r = pd.read_json(p, lines=True, dtype=str)
        lines.append(f"| {desc} | {(r.pred == r.answer).mean():.3f} |")

repo = f"{HfApi().whoami()['name']}/{args.name}"
card = Path("MODEL_CARD.md").read_text(encoding="utf-8")
for k, v in {"REPO": args.repo_url, "HF_REPO": repo, "N_FIT": args.n_fit, "N_SYN": args.n_syn, "N_TOTAL": args.n_total,
             "N_REWRITTEN": args.rewritten, "VAL_TABLE": "\n".join(lines)}.items():
    card = card.replace("{{" + k + "}}", v)
assert "{{" not in card
Path(args.adapter, "README.md").write_text(card, encoding="utf-8")
print(card[card.index("## Validation"):][:1500])

HfApi().create_repo(repo, exist_ok=True)
HfApi().upload_folder(folder_path=args.adapter, repo_id=repo, ignore_patterns=["*-merged*"])
print("published https://huggingface.co/" + repo)
