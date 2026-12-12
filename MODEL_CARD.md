---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
language:
- uk
library_name: peft
pipeline_tag: text-generation
tags:
- math
- program-of-thought
- lora
- unsloth
- distillation
license: gemma
---

# MamayLM-4B · Ukrainian grade-5 math · program-of-thought LoRA

LoRA adapter for [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0).
Given a grade-5 math word problem in Ukrainian, the model writes a short Python program that stores the result
in a variable `answer`. The program is executed outside the model, and its value is the answer.
Arithmetic is done by Python with exact `Fraction` and `Decimal`. The model's job is to choose the operations.

Made for Homework 4 of the UCU Artificial Intelligence 2026 course.
Code and report: {{REPO}}

## Example

Input (user turn):

```
Ти розв'язуєш задачі з математики за 5 клас, записуючи розв'язок як програму на Python. Правила: ...

Задача: Автобус проїхав 222 км за 6 год. Знайди його швидкість у км/год.
```

Output:

```python
# Треба знайти швидкість: відстань поділити на час.
distance = 222
time = 6
answer = Fraction(distance, time)
```

The full system prompt is `SYSTEM["pot"]` in `src/mathslm/prompts.py`. The executor and answer normalisation are in
`src/mathslm/executor.py` and `src/mathslm/answers.py`.

## Training data

All training problems come from the competition `train.csv` or from my own generator. No test problems and no
external copies of the dataset were used.

| Source | Problems | Verified programs used |
|---|---|---|
| `train.csv`, 80% "fit" part (stratified by skill, seed 42) | 1,220 | {{N_FIT}} |
| Synthetic problems from a rule-based generator (29 skills) | 5,700 | {{N_SYN}} |
| **Total** | | **{{N_TOTAL}}** |

- **Teacher.** `Qwen/Qwen3-4B` (thinking off, temperature 0.7) wrote 4 Python programs per problem. A program is
  kept only if executing it gives exactly the reference answer. At most 2 programs per problem.
- **Synthetic problems.** One Python function per skill draws random numbers, fills a Ukrainian template and computes
  the exact answer (e.g. «Автобус проїхав 222 км за 6 год. Знайди його швидкість у км/год.» → 37). The 9 weakest
  skills got twice as many problems. Any problem whose text matches a validation or test problem is dropped.
- **Integer-division fix.** The teacher often wrote `a // b` for ordinary division when the result happened to be
  whole, and the first adapter learned that `:` means `//` (e.g. `138 : 10` → 13). In programs for problems that do not
  ask for a quotient or remainder, `a // b` was rewritten to `Fraction(a, b)` and the program was executed again.
  {{N_REWRITTEN}}
- The 20% validation part of `train.csv` is never used for training, in-prompt examples or synthetic data.

## Training setup

| | |
|---|---|
| Method | supervised fine-tuning, LoRA (Unsloth + TRL `SFTTrainer`) |
| LoRA | r = 16, alpha = 16, dropout 0, all attention and MLP projections of the language model, vision tower frozen |
| Precision | 16-bit base weights (bfloat16), no quantisation |
| Optimiser | AdamW 8-bit, lr 2e-4, cosine schedule, 20 warmup steps |
| Batch | 8 × 2 gradient accumulation = 16 |
| Epochs | 2 |
| Sequence length | 1024 |
| Loss | on the assistant answer only (`train_on_responses_only`) |
| Hardware | 1 × NVIDIA T4 (Kaggle) |

Training script: `scripts/train_sft.py`.

## Validation accuracy

306 problems (20% of `train.csv`, stratified by skill, seed 42), exact match after canonical formatting.

{{VAL_TABLE}}

## Limitations

- Errors that remain are misunderstandings, not arithmetic: a wrong operation in percentage problems, the wrong
  direction of a unit conversion, and rare use of integer division. Python executes a wrong operation exactly.
- The model is trained for one output format (a single Python code block). Free-form chat quality was not evaluated.
- The generated program must be executed in a sandbox (a separate process with a time limit). Do not run it unsandboxed.

## Usage

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("{{HF_REPO}}", torch_dtype="bfloat16", device_map="auto")
tok = AutoTokenizer.from_pretrained("{{HF_REPO}}")
```

Then build the prompt with `build_messages(statement, "pot")` from the repository and run the returned code with
`run_program` from `src/mathslm/executor.py`.
