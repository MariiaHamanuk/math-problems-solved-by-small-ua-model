# How to run

Kaggle, GPU T4 x2, Internet on, secret `HF_TOKEN`.

| Notebook | What |
|---|---|
| `01_teacher_and_data` | synthetic problems, Qwen3-4B and MamayLM verified solutions, few-shot pool |
| `02_prompting` | 7 strategies × Gemma / MamayLM on validation |
| `03_finetune` | LoRA SFT (Unsloth), upload to HF |
| `04_eval_and_submit` | fine-tuned models on validation, submissions |

Each notebook takes `outputs/` of the previous one as input.

Validation: 20% of `train.csv`, stratified by skill, `random_state=42`.

Tests: `MATHSLM_DATA=<data dir> pytest tests`
