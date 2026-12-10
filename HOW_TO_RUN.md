# How to run

Kaggle, GPU T4 x2, Internet on, secret `HF_TOKEN`.

| Notebook | What |
|---|---|
| `01_teacher_and_data` | synthetic problems, verified Qwen3-4B solutions |
| `02_prompting` | few-shot pool, zero-shot strategies on validation, prompting submission |
| `03_finetune` | LoRA SFT (Unsloth), upload to HF |
| `04_eval_and_submit` | fine-tuned models on validation, submissions |
| `05_grpo` | GRPO with thinking, base vs trained on validation |

Each notebook takes `outputs/` of the previous one as input.

Validation: 20% of `train.csv`, stratified by skill, `random_state=42`.

Tests: `MATHSLM_DATA=<data dir> pytest tests`
