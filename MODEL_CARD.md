---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
language:
- uk
library_name: peft
tags:
- math
- program-of-thought
- lora
- unsloth
license: gemma
---

# MamayLM-4B · Ukrainian grade-5 math · program-of-thought LoRA

LoRA adapter for `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`. Given a grade-5 math word problem in Ukrainian, the model writes a short Python program that stores the result in `answer`. The program is then executed outside the model.

## Training data
- **Train split of the competition data**: the 80% "fit" part of `train.csv` (stratified by skill, seed 42). The 20% validation part is never used for training.
- **Teacher solutions**: `Qwen/Qwen3-4B` (no thinking, temperature 0.7, 4 samples per problem) wrote Python programs. We kept a program only if executing it gave exactly the reference answer, with at most 2 programs per problem.
- **Synthetic problems**: <N> new problems from our own template generator covering 29 skills. The generator computes exact answers. Problems that match any validation or test statement are dropped. Teacher programs were verified against the generated answers in the same way.
- **Self-distillation**: verified programs that MamayLM itself sampled (rejection sampling, 8 samples per problem).

Total: <N> examples.

## Training setup
Unsloth, 16-bit LoRA with r=16 and alpha=16 on all attention and MLP projections of the language model. 2 epochs, lr 2e-4 with cosine schedule, effective batch 16, loss on responses only. Trained on 1× T4.

## Validation accuracy (306 problems from train.csv)
| Model / inference | Accuracy |
|---|---|
| MamayLM base, best prompting | <acc> |
| this adapter, greedy | <acc> |
| this adapter, self-consistency (8 samples) | <acc> |

## Usage
Prompt and answer extraction: see the GitHub repository (<link>), `src/mathslm/prompts.py` (strategy `pot`) and `src/mathslm/executor.py`.
