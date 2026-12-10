---
title: Homework 4 -- Grade-5 Ukrainian Math with a Small Language Model
author: Mariia Hamaniuk
course: Artificial Intelligence · UCU
date: 2026-12-10
---

## Summary

The task is to answer grade-5 Ukrainian math word problems with an open model of about 4B parameters. A submission is scored by exact-match accuracy.

The main idea is **program-of-thought (PoT)**. The model does not compute the answer itself. It writes a short Python program, we run that program, and its result is the answer. This removes arithmetic errors, the main weakness of small models.

| Submission | Validation (306) | Test (3,561, leaderboard) |
|---|---|---|
| MamayLM-4B, zero-shot PoT + CoT fallback (prompting only) | 0.899 | 0.880 |
| MamayLM-4B + LoRA distilled from Qwen3-4B, same inference | **0.987** | **0.995** |

Code and notebooks: [github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model](https://github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model).

## Setup

- **Validation split.** 20% of `train.csv` (306 problems), stratified by `skill`, `random_state=42`. It is never used for training, few-shot examples or synthetic data. All model choices were made on it.
- **Models.**
  - `google/gemma-3-4b-it`;
  - `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, Gemma 3 4B further trained for Ukrainian;
  - `Qwen/Qwen3-4B`, used only as a teacher.
- **Hardware.** Kaggle, 2× T4.
- **Pipeline.** Four notebooks:
  1. synthetic data and teacher solutions;
  2. prompting;
  3. fine-tuning;
  4. evaluation and submission.

## Method

### Answer extraction

- **PoT.** The prompt asks for one Python block that keeps exact numbers:
  - decimals as `Decimal('8.586')`, fractions as `Fraction(3, 4)`;
  - `//` and `%` for quotient and remainder;
  - the result stored in `answer`.
  
  The program runs in a separate `python -I` process with a 5-second timeout. `answer` is read back as an exact fraction and formatted the way the dataset expects: an integer, `a/b`, or a decimal with a comma when the problem uses decimal commas.
- **CoT.** Step-by-step reasoning in Ukrainian that ends with `Відповідь: <число>`. The number after the last «Відповідь» is parsed.
- **Fallback.** When a PoT program crashes or returns nothing, the CoT answer is used instead.

### Prompting strategies

| Name | Description |
|---|---|
| `zs_direct` | answer only |
| `zs_cot` | zero-shot chain of thought |
| `zs_plan` | write a plan first, then solve |
| `zs_pot` | zero-shot program of thought |
| `fs_cot`, `fs_pot` | 3 worked examples of the **same skill**, taken from verified teacher solutions on the training part |
| `sc_pot` | few-shot PoT, 8 samples at T=0.7, majority vote |
| `X+Y` | strategy X with Y as fallback for empty answers |

Greedy decoding is used unless stated otherwise.

### Teacher data (distillation from Qwen3-4B)

- Qwen3-4B (thinking off, T=0.7) solved every training problem twice in PoT and twice in CoT.
- Each solution was **checked against the reference answer**, and only correct ones were kept.
- Teacher accuracy per sample: 95.8% for PoT and 96.1% for CoT.

### Synthetic data

We wrote a rule-based generator (`src/mathslm/synth.py`) with one function for each of the 29 skills. Each function:
1. draws random numbers within sensible limits;
2. fills one of several Ukrainian templates;
3. computes the exact answer itself with `Fraction` and `Decimal`.

Example: *«Автобус проїхав 222 км за 6 год. Знайди його швидкість у км/год.»* → `37`.

- **Size.** 150 problems per skill. For the 9 skills where the models were weakest on validation, there are twice as many, 300 each. That gives 5,700 problems in total, with seed 2026.
- **Leakage guard.** Any problem that matches a validation or test statement is dropped.
- **Verification.** Qwen3-4B wrote one PoT program per problem, and a program was kept only if its result matched the generator's answer. 5,417 of 5,700 passed (95.0%).

### Fine-tuning

- **Method.** LoRA SFT of MamayLM with Unsloth: r=16, α=16, on all attention and MLP projections.
- **Training.** 2 epochs, lr 2e-4 with a cosine schedule, effective batch 16, 8-bit AdamW.
- **Loss** is computed on the response tokens only.
- **Data.** Only verified PoT solutions, at most 2 per problem, in two variants:

| Model | Training examples |
|---|---|
| `mamay-pot-train` | 2,303 (training part of `train.csv` only) |
| `mamay-pot-full` | 7,720 (2,303 + 5,417 synthetic) |

## Results

### Validation accuracy

| Strategy | Gemma-3-4B | MamayLM-4B | MamayLM + LoRA (train) | MamayLM + LoRA (full) |
|---|---|---|---|---|
| `zs_direct` | 0.670 | 0.729 | | |
| `zs_plan` | | 0.840 | | |
| `zs_cot` | 0.856 | 0.876 | | |
| `zs_pot` | 0.902 | 0.801 | **0.990** | 0.987 |
| `zs_pot+zs_cot` | 0.944 | 0.899 | | |
| `fs_cot` | 0.941 | 0.941 | | |
| `fs_pot` | 0.984 | 0.994 | | |
| `sc_pot` | | **0.997** | | |

![Validation accuracy per skill and run (yellow = 1.0, dark = 0.5 or lower)](images/per_skill.png)

### Observations

1. **Writing code beats reasoning in text.** For every model, the best PoT variant is clearly ahead of the best CoT variant: 0.994 against 0.941 for MamayLM with few-shot. The model only has to set up the computation, and Python does the arithmetic.
2. **Zero-shot PoT is limited by format, not by math.** Base MamayLM left **34 of 306** problems with no answer under `zs_pot`. Typical failures:
   - `from fractions import gcd`, which was removed in Python 3.9 and makes the program crash. This caused 19 of the 34 empty answers, all in `N-GCD` and `N-LCM`;
   - printing the result instead of assigning `answer` (half of the `MOTION` failures).
   
   The skills hit hardest were `N-GCD` and `N-LCM` (0% each), `MOTION` (33%) and `N-DIVREM` (50%). The CoT fallback recovers part of this (0.899).
3. **Few-shot examples fix the format.** Three same-skill examples raise MamayLM PoT from 0.801 to 0.994. Self-consistency adds a little more (0.997), at 8× the generation cost.
4. **Gemma vs MamayLM.** Zero-shot, Gemma follows the PoT format better (0.902 against 0.801). With examples, MamayLM is slightly stronger on every strategy. We chose MamayLM as the base for fine-tuning.
5. **Distillation removes the need for examples.** After LoRA SFT, plain zero-shot PoT reaches **0.990** with **no empty answers**. That is +19 points over the same base model under the same strategy. It matches few-shot and self-consistency prompting while using a short prompt and a single sample. On test, the fine-tuned submission scored **0.995**, against 0.880 for the prompting submission with the same inference setup.
6. **Synthetic data had no measurable effect.** The full model (0.987) and the train-only model (0.990) differ by one problem out of 306, which is within noise. The training part alone is already enough to learn the format. Template problems are simpler and less varied than the real ones, so they add little new signal.

### Remaining errors

- `mamay-pot-train` makes 3 errors on validation, all in `D-MUL10`. The answer is a non-integer such as `69/5`, but the program used integer division `//` and returned `13`. The prompt mentions `//` for «неповна частка» (integer quotient), and the model over-applies that rule.
- `mamay-pot-full` additionally fails one `P-PCT` and one `U-LEN` problem.

## Checks

### Data leakage

- **Code guards.**
  - Validation is excluded from teacher generation, few-shot examples and training: by split, and again by statement text before training.
  - Synthetic problems that match a validation or test statement are removed.
  - Test answers are never available.
- **Check on the final files.** After normalising case, whitespace and apostrophes, we compared all statements in the training data (teacher solutions plus synthetic) with validation and test. **0 matches with validation and 0 with test.**
- **Remaining caveat.** The generator templates follow the skill taxonomy and style of the training data. The synthetic problems are therefore similar in style to test problems, although none is identical.
- **Consistency.** Validation and test agree closely (0.899 vs 0.880 for prompting, 0.987 vs 0.995 for the fine-tuned model). We see no sign of overfitting to validation.

### Gemma 3 and float16

Gemma 3 can overflow in float16.
- **Inference:** Gemma and MamayLM run in **bfloat16**. Only Qwen3 runs in float16, because it does not overflow.
- **Training:** fine-tuning uses **Unsloth**, which handles Gemma 3 on T4 GPUs.
- **Monitoring:** empty predictions are counted for every run. The fine-tuned model had 0 empty answers on validation and 0 on test after the fallback.

## Bonus

- **Distillation from Qwen3 into MamayLM.** Verified Qwen3-4B programs were used to train MamayLM. Effect on validation: zero-shot PoT goes from 0.801 to 0.990, and the test score from 0.880 to 0.995.
- **Synthetic training data with verified answers.** Generated by our own code and checked by executing the teacher's programs. The measured effect on validation is −0.003, i.e. none.

## Limitations

- The prompting submission used `zs_pot+zs_cot`. `fs_pot` and `sc_pot` reach 0.994–0.997 on validation and would probably have scored much closer to the fine-tuned model on test.
- About 10 validation problems per skill means per-skill numbers are noisy: one problem is about 10 points.
- The synthetic generator covers each skill with only a few templates. Multi-step problems or paraphrasing with an LLM would make it more useful.
- Kaggle T4 GPUs have no fast bfloat16, and plain `transformers.generate` is slow. A full test pass takes several hours, which limited how many configurations we could evaluate on test.

## Reproducibility

`HOW_TO_RUN.md` lists the notebooks and their inputs. Each notebook clones this repository and takes the `outputs/` of the previous one as input. Test predictions are saved in parts of 128 problems, so a run that is cut off resumes where it stopped.
