import argparse
import re
import sys

sys.path.insert(0, "src")

import pandas as pd
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from mathslm.answers import format_value
from mathslm.data import split_train_val
from mathslm.executor import extract_code, run_programs
from mathslm.llm import MODELS
from mathslm.prompts import build_messages

REM = "неповн|остач|цілу частину|мішаним|цілих|залиш"
T = r"(?:\([^()]*\)|[\w.]+(?:\([^()]*\))?)"
DIV = re.compile(rf"({T})\s*//\s*({T})")

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="mamay")
ap.add_argument("--epochs", type=float, default=2)
args = ap.parse_args()

_, val = split_train_val()
df = pd.concat([pd.read_json(p, lines=True, dtype=False) for p in args.data])
df = df[df.correct & (df.family == "pot") & ~df.statement.isin(val.statement)].reset_index(drop=True)
m = df.response.str.contains("//", regex=False) & ~df.statement.str.contains(REM, case=False)
df.loc[m, "response"] = df.response[m].map(lambda s: DIV.sub(r"Fraction(\1, \2)", s))
vals = run_programs([extract_code(s) for s in df.response[m]])
df.loc[m, "correct"] = [v is not None and format_value(v, s) == a for v, s, a in zip(vals, df.statement[m], df.answer[m])]
print(m.sum(), "rewritten //", df.correct[m].sum(), "still correct")
df = df[df.correct].groupby("id").head(2)
print(len(df), df.source.value_counts().to_dict())

model, tok = FastModel.from_pretrained(MODELS.get(args.base, args.base), max_seq_length=1024, load_in_4bit=False)
model = FastModel.get_peft_model(model, finetune_vision_layers=False, r=16, lora_alpha=16, lora_dropout=0, random_state=3407)
tok = get_chat_template(tok, "gemma-3")

texts = [tok.apply_chat_template(build_messages(r.statement, "pot") + [{"role": "assistant", "content": r.response}],
                                 tokenize=False).removeprefix("<bos>") for r in df.itertuples()]
trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=Dataset.from_dict({"text": texts}).shuffle(seed=0),
    args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=8, gradient_accumulation_steps=2,
                   num_train_epochs=args.epochs, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=20,
                   optim="adamw_8bit", logging_steps=10, save_strategy="no", report_to="none", output_dir="/tmp/sft"),
)
trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n")
trainer.train()
model.save_pretrained(args.out)
tok.save_pretrained(args.out)
model.save_pretrained_merged(args.out + "-merged", tok)
