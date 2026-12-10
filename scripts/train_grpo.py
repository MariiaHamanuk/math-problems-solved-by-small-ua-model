import argparse
import re
import sys

sys.path.insert(0, "src")

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import pandas as pd
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from mathslm.answers import parse_answer
from mathslm.data import split_train_val
from mathslm.llm import MODELS
from mathslm.prompts import build_messages

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=150)
args = ap.parse_args()

fit, val = split_train_val()
q = pd.read_json("outputs/solutions/Qwen3-4B__fit.jsonl", lines=True, dtype=False)
acc = q[q.family == "cot"].groupby("id").correct.mean()
fit = fit[~fit.statement.isin(val.statement)].assign(acc=fit.id.map(acc).fillna(0))
fit = fit.sample(frac=1, random_state=0).sort_values("acc", kind="stable").head(args.steps)
print(len(fit), fit.acc.mean())

ds = Dataset.from_dict({"prompt": [build_messages(s, "think") for s in fit.statement],
                        "answer": fit.answer.tolist(), "statement": fit.statement.tolist()})
FMT = re.compile(r"\s*<think>.+?</think>\s*Відповідь:\s*\S+\s*", re.S)


def text(c):
    return c[0]["content"] if isinstance(c, list) else c


def correct(completions, answer, statement, **kw):
    return [2.0 * (parse_answer(text(c), s) == a) for c, a, s in zip(completions, answer, statement)]


def form(completions, **kw):
    return [0.5 * bool(FMT.fullmatch(text(c))) for c in completions]


model, tok = FastModel.from_pretrained(MODELS["mamay"], max_seq_length=1024, load_in_4bit=False)
model = FastModel.get_peft_model(model, finetune_vision_layers=False, r=16, lora_alpha=16, lora_dropout=0, random_state=3407)
tok = get_chat_template(tok, "gemma-3")

trainer = GRPOTrainer(
    model=model, processing_class=tok, reward_funcs=[correct, form], train_dataset=ds,
    args=GRPOConfig(learning_rate=5e-6, weight_decay=0.1, warmup_ratio=0.1, lr_scheduler_type="cosine", optim="adamw_8bit",
                    per_device_train_batch_size=4, num_generations=4, temperature=0.8, max_completion_length=640,
                    max_steps=args.steps, max_grad_norm=0.1, logging_steps=5, save_strategy="no", report_to="none",
                    output_dir="/tmp/grpo"),
)
trainer.train()
model.save_pretrained(args.out)
tok.save_pretrained(args.out)
model.save_pretrained_merged(args.out + "-merged", tok)
