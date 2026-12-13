# How to run

Kaggle, GPU T4 x2, Internet on, secret `HF_TOKEN`, competition data as input. Each notebook clones this repository and copies `outputs/` of its input notebooks.

| Notebook | What | Inputs |
|---|---|---|
| `01_teacher_and_data` | synthetic problems, verified Qwen3-4B solutions | — |
| `02_prompting` | few-shot pool, prompting strategies for Gemma 3 and MamayLM on validation, prompting submission | 01 |
| `03_finetune` | LoRA SFT (Unsloth), both variants, upload to HF | 01 |
| `04_eval_and_submit` | fine-tuned models on validation, test submissions, voting, HF model card | 02, 03 |
| `05_grpo` | GRPO with thinking, base vs trained on validation | 01, 02 |

Validation: 20% of `train.csv`, stratified by skill, `random_state=42`.

Tests: `MATHSLM_DATA=<data dir> pytest tests`
