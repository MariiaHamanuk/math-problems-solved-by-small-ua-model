---
title: Homework 4. Ukrainian School Math with Small Language Models
author: Mariia Hamaniuk
course: Artificial Intelligence · Ukrainian Catholic University
date: 2026-12-10
---

## Summary

The task is to make a small open language model, about 4 billion parameters, solve grade-5 math word problems in Ukrainian. The metric is exact-match accuracy. The main idea is program-of-thought: the model writes Python code, I run it, and its result is the answer. A language model predicts the digits of a result token by token instead of computing them, so moving the arithmetic to Python removes calculation errors. It does not remove misunderstanding: if the model chooses the wrong operation, the code computes the wrong thing exactly.

What I tried: prompting two base models with eight strategies; distillation from a stronger teacher model; synthetic problems from my own generator; error analysis and a second training round; examples in the prompt on top of fine-tuning; reinforcement learning of a reasoning model. The best test score is 0.995 after fine-tuning, against 0.880 for prompting.

Code: [github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model](https://github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model)

## Setup

- Validation: 20 percent of the training file (306 problems), stratified by skill with a fixed seed. It is never used for training, in-prompt examples or synthetic data.
- Models: Gemma 3 with 4 billion parameters (instruction-tuned), MamayLM (Gemma 3 further trained for Ukrainian), and Qwen3 with 4 billion parameters as the teacher.
- Hardware: Kaggle with two NVIDIA T4 graphics processors.
- Answers: a program runs in a separate process with a five-second limit and uses exact fractions and decimals, because floating-point rounding would break exact matching. In chain-of-thought mode the model reasons in text and ends with the line «Відповідь: ...». If a program crashes or gives nothing, a chain-of-thought answer is used as a fallback.

## Prompting

Validation accuracy, Gemma 3 and MamayLM:

- answer only: 0.670 and 0.729;
- zero-shot chain-of-thought: 0.856 and 0.876;
- plan first, then solve: not tested and 0.840;
- zero-shot program-of-thought: 0.902 and 0.801;
- zero-shot program-of-thought with chain-of-thought fallback: 0.944 and 0.899;
- few-shot chain-of-thought, with three verified teacher solutions of the same skill: 0.941 and 0.941;
- few-shot program-of-thought: 0.984 and 0.994;
- self-consistency, few-shot program-of-thought sampled eight times with a majority vote: not tested and 0.997.

Code beats text reasoning. Without examples, program-of-thought is limited by format: base MamayLM left 34 problems without an answer, because of an outdated import that crashes in modern Python and because it printed the result instead of storing it. Three examples fix the format and raise MamayLM from 0.801 to 0.994. With examples MamayLM is slightly stronger than Gemma, so I fine-tuned MamayLM. The prompting submission used zero-shot program-of-thought with the fallback and scored 0.880 on the test set of 3,561 problems; the stronger few-shot strategies were not submitted.

## Distillation and synthetic data

- Teacher data. Qwen3, with thinking off and temperature 0.7, solved every training problem twice as a program and twice as text. Only answers matching the reference were kept, about 96 percent.
- Synthetic data. A rule-based Python generator has one function per skill (29 skills). It draws random numbers, fills a Ukrainian template and computes the exact answer, for example «Автобус проїхав 222 км за 6 год. Знайди його швидкість у км/год.» with answer 37. There are 5,700 problems, twice as many for the 9 weakest skills, and any problem matching a validation or test text is dropped. Qwen3 wrote a program for each, and 5,417 reproduced the generator's answer.
- Fine-tuning. Supervised fine-tuning of MamayLM with low-rank adaptation in the Unsloth library: rank 16 on all attention and feed-forward layers, two passes, learning rate 0.0002 with a cosine schedule, 16 examples per step, loss only on the answer, at most two verified programs per problem.

The model trained on the training part only (2,303 examples) reaches 0.990 on validation. The model with synthetic data (7,720 examples) reaches 0.987 on validation and 0.995 on test. That is 19 points above the same base model and prompt, with no empty answers: the level of few-shot and self-consistency prompting, but with a short prompt and one sample. The two models differ by one problem, so synthetic data had no measurable effect.

![Validation accuracy per skill and per run, first round. Yellow means 1.0, dark means 0.5 or lower.](images/per_skill.png)

## Error analysis and second round

Almost all validation errors were the same: for «Обчисли: 138 : 10» the program used integer division and returned 13 instead of 13.8. The prompt told the model to use integer division for an incomplete quotient, and the teacher also used it for ordinary division whenever the result was whole (934 programs), so the model learned that the colon sign means integer division. Python executed the wrong operation exactly. On the test set, 6 saved programs use integer division where no quotient or remainder is asked and the result changes: about a third of the roughly 17 test errors.

Fix: the prompt now asks for exact fractions and allows integer division only for quotient or remainder questions. In the training data such divisions are rewritten as fractions and every rewritten program is run again: 589 of 616 stayed correct. Dropping them instead would remove almost all examples of multi-digit division. Both models are trained again and evaluated with and without three examples in the prompt, to see whether examples still help after fine-tuning.

## Reinforcement learning

The goal is a model that reasons before answering, trained only from answers that can be checked. I used group relative policy optimisation: the model writes four answers per problem, and the update favours answers above their group average. The reward is 2 for a correct answer and 0.5 for reasoning inside thinking tags. MamayLM with low-rank adaptation was trained for 150 steps on the hardest training problems, ranked by teacher failures, in 75 minutes on one processor.

With the same reasoning prompt, validation accuracy rose from 0.703 to 0.905. The base model ignores the instruction to reason and writes only the answer line, about 14 characters, so it is close to answer-only prompting. After training every answer starts with written reasoning, about 160 characters, learned from the correctness reward alone. The format reward stayed at zero: the model never used the thinking tags. The remaining errors are mistakes inside the text reasoning (for the quotient of 346 by 12 it found remainder 10 and still answered 21 instead of 28), so this model stays well below program-of-thought and is not submitted.

## Checks and limitations

- Data leakage. Validation is excluded from teacher data, examples and training, by the split and again by text comparison before training. After normalising case, spaces and apostrophes, the training texts have 0 matches with validation and 0 with test. Validation and test agree: 0.899 against 0.880, and 0.987 against 0.995. Synthetic templates still follow the style of the training data.
- Overflow. Gemma 3 overflows in standard 16-bit floating point, so Gemma and MamayLM run in the 16-bit brain floating-point format, which has the range of 32-bit floats, and training uses Unsloth. Empty predictions are counted for every run.
- Limitations. About 10 validation problems per skill make per-skill numbers noisy; the generator has few templates per skill; T4 processors are slow with brain floating point, so a test pass takes hours, which limited how many configurations reached the test.

## How to run

All notebooks run on Kaggle with two T4 processors, internet on, the Hugging Face token as the secret HF_TOKEN and the competition data as input. Each clones this repository and copies the outputs of its input notebooks.

1. 01_teacher_and_data: synthetic problems and verified teacher solutions.
2. 02_prompting: prompting strategies and the prompting submission. Input: notebook 1.
3. 03_finetune: trains both models. Input: notebook 1.
4. 04_eval_and_submit: validation and the fine-tuned submission. Inputs: notebooks 2 and 3.
5. 05_grpo: reinforcement learning. Inputs: notebooks 1 and 2.

Long steps have time limits under the 12-hour Kaggle limit, and test predictions are saved in parts of 128 problems, so an interrupted run resumes where it stopped.
