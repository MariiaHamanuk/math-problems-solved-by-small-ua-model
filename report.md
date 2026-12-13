---
title: Homework 4. Ukrainian School Math with Small Language Models
author: Mariia Hamaniuk
course: Artificial Intelligence · Ukrainian Catholic University
---

## Summary

Task: make a small open language model solve grade-5 math word problems in Ukrainian. Language model predicts the digits of a result token by token instead of computing them, even though this predictions generally work but there is a lot of mistakes e.g. when it comes to long computations. On the other hand code that is written correctly removes calculation errors that's why pot is used here. But if the model chooses the wrong operation, the code computes the wrong thing.

What I tried: prompting 2 base models with 8 strategies, distillation from teacher model, synthetic data, error analysis and a second training round, examples in the prompt on top of fine-tuning, rl of a reasoning model.

Code: [https://github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model](https://github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model)

Model: [https://huggingface.co/Mariia-Hamaniuk/MamayLM-4B-uk-math-pot-lora](https://huggingface.co/Mariia-Hamaniuk/MamayLM-4B-uk-math-pot-lora)

## Setup

- Validation: 20% of the training file, stratified by skill with a fixed seed. It is never used for training, in-prompt examples and synthetic data.
- Models: Gemma 3 4B (instruction-tuned), MamayLM, and Qwen3 4B as teacher.
- Hardware: Kaggle GPU T4x2
- Answers: CoT ends with the line "Відповідь: ..." and is the fallback when program returns nothing.

## Prompting

Validation accuracy of all strategies for both models: Figure 1 (appendix).

Text reasoning is obviously worse than code. Without examples pot is limited: base MamayLM left 34 problems unanswered (e.g. printing result not returning). With examples MamayLM is slightly stronger, so I fine-tuned it. The prompting submission used the zs variant and scored 0.880 on test. Weakest skills when prompting (Figure 2): reducing fractions (0.46–0.82), mixed numbers (0.43–0.71), rounding, divisibility and division with remainder. Answer only fails on multi-step problems: ordering numbers (0.00–0.33), two-step word problems (0.17–0.25). MamayLM zero-shot PoT scores 0.00 on GCD and LCM: the programs crash on an outdated import. Few-shot PoT removes almost all of these.

## Distillation and synthetic data

- Teacher data: Qwen3, with thinking off (thinking is a costly process for which I had no need to do that because it got 96% answers right w/o it) and temperature 0.7 (this is what recomended by authors when thinking is off), solved every training problem twice as program and text. Only right answers were kept.
- Synthetic data: A rule-based Python generator has one function per skill (29 skills). It fills a template with random numbers and computes answer, e.g. "Автобус проїхав 67 км за 6 год. Знайди його швидкість у км/год.". 5,700 problems, double for the 9 weakest skills, minus any matching validation or test, 5,417 teacher programs reproduced the answer.
- SFT of MamayLM with LoRA (Unsloth lib): rank 16 on all attention and feed-forward layers, two epoch, lr 0.0002 (standard for lora) with a cosine schedule, 16 examples per step, loss only on the answer, at most 2 verified programs per problem.

The model trained on the training part (2,303) reaches 0.99 on val. Model with synthetic data (7,720 ex) reaches 0.987 on val and 0.995 on test. Synthetic data had no measurable effect. Compared with the best prompting on the same validation split: self-consistency 0.997 and few-shot PoT 0.994 need three examples in the prompt (and eight samples for self-consistency); the fine-tuned model reaches 0.987 (first round) and 1.000 (second round) with no examples and one sample.

## Error analysis and second round

Errors were the same: for «Обчисли: 138 : 10» the program used integer division. The prompt told the model to use integer division for an integer quotient, and the teacher also used it for division, model learned that ":" means integer division.

Fix: prompt asks for exact fractions and allows integer division only when it is rigorously asked. Both models are trained again. Result on val: w/o examples both models reach 1.000, the above error is gone. With old three examples in the prompt they get worse cause bring the habit back (0.994 and 0.997).

## Final submission: voting and self-consistency on uncertain problems

The best submission scored 1 on private leaderboard. It combines saved greedy test runs of fine-tuned MamayLM: the second-round model w/o examples, the same model with 3 examples in the prompt, and cot answers where a program gave none. The first run's answer is kept unless the problem is flagged as uncertain: runs disagree, run gave no answer, program uses integer division incorectly, the answer is not whole, although the statement has only whole numbers and no fraction or division sign.

For flagged problems the second-round model writes 8 more programs, and answer is majority vote over them and the greedy runs. Every answer is still produced by a model program: the rules only decide where to spend extra samples. The signals come from validation error analysis, test answers were never seen. First tested on validation. On test 27 of 3,561 problems were flagged and the vote changed 3 answers.

Selected submissions: sub_vote.csv (notebook 4, version 14; public 0.99812, private 1.000) and sub_ft.csv (notebook 4, version 3; public 0.99719, private 0.99919).

## Reinforcement learning

Grouped relative policy optimisation: 4 answers per problem, the update favours those above their group average, reward 2 for a correct answer and 0.5 for reasoning inside thinking tags. MamayLM with LoRa, 150 steps on the hardest problems, 75 minutes on one T4 GPU. With the same reasoning prompt val accuracy rose from 0.703 to 0.905. The base model ignores the instruction to reason and writes answer, after training every answer starts with reasoning. The format reward stayed at 0: thinking tags were never used. Remaining errors are mistakes in text reasoning, so it stays below PoT.

## Checks and limitations

- No data leakage beacuse: Val is excluded from teacher data, examples and training, by the split and again by text comparison before training. After normalising case, spaces and apostrophes, the training texts have 0 matches with validation and 0 with test. Validation and test agree.
- Limitations: About 10 validation problems per skill make per-skill numbers noisy, the generator has few templates per skill.

## How to run

Kaggle GPU T4x2, internet on, hf token as the secret HF_TOKEN and competition data as input, each notebook clones the repo. (1) 01_teacher_and_data: synthetic problems and teacher solutions, (2) 02_prompting, input 1; (3) 03_finetune, input 1; (4) 04_eval_and_submit: validation, submissions and voting, inputs 2 and 3; (5) 05_grpo, inputs 1 and 2.

## References

- Chain-of-thought: Wei et al., 2022, arXiv:2201.11903.
- Program-of-thought: Chen et al., 2022, arXiv:2211.12588.
- Plan-and-solve: Wang et al., 2023, arXiv:2305.04091.
- Self-consistency: Wang et al., 2022, arXiv:2203.11171.
- LoRA: Hu et al., 2021, arXiv:2106.09685.
- GRPO: Shao et al., DeepSeekMath, 2024, arXiv:2402.03300.
- Qwen3: Qwen Team, 2025, arXiv:2505.09388.
- Code: Unsloth ([https://github.com/unslothai/unsloth](https://github.com/unslothai/unsloth)), TRL ([https://github.com/huggingface/trl](https://github.com/huggingface/trl)), Transformers ([https://github.com/huggingface/transformers](https://github.com/huggingface/transformers)).
- Models: google/gemma-3-4b-it, INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0, Qwen/Qwen3-4B.

## Appendix

![Figure 1: Validation accuracy of every approach (306 problems); the axis starts at 0.65. Few-shot: three verified teacher solutions of the same skill in the prompt.](images/accuracy.png)

![Figure 2: Validation accuracy per skill for Gemma 3, MamayLM and the fine-tuned model. Empty cell means 1.00; skills are sorted from the hardest. zs: zero-shot, fs: few-shot (three examples), CoT: chain-of-thought, pot: program-of-thought, SFT: supervised fine-tuning.](images/per_skill.png)
