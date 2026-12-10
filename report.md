---
title: Homework 4. Ukrainian School Math with Small LLMs
author: Mariia Hamaniuk
course: Artificial Intelligence · Ukrainian Catholic University
date: 2026-12-10
---

## Summary

Task is to make a small open language model solve grade-5 math word problems in Ukrainian. Metric is accuracy.

Main idea is program-of-thought prompting. Instead of computing the answer itself, the model writes Python code, then I run that program, and its result is the answer. LM does not execute arithmetic, it predicts the digits of the result token by token. Moving the calculation to Python removes this kind of error (long calculations often go wrong). It does not fix that the model can still misunderstand the problem and choose the wrong operation, so even with a perfect code answer will be wrong.

Final results:

- Prompting only: the base MamayLM model writes a program without examples, with step-by-step text reasoning as a fallback when the program fails. Validation accuracy is 0.899 on 306 problems, and the test score on the leaderboard is 0.880 on 3,561 problems.
- Fine-tuning: MamayLM after low-rank adaptation, trained on verified solutions from the Qwen3 model and run in exactly the same way. Validation accuracy is 0.987, and the test score is 0.995.

Code and notebooks: [github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model](https://github.com/MariiaHamanuk/math-problems-solved-by-small-ua-model).

## Setup

- Validation split. We took 20 percent of the training file (306 problems), stratified by skill, with a fixed random seed of 42. It is never used for training, for in-prompt examples or for synthetic data. All model choices were made on it.
- Models:
  - Gemma 3 with 4 billion parameters, instruction-tuned, from Google;
  - MamayLM, the same Gemma 3 model further trained for Ukrainian by INSAIT, the Institute for Computer Science, Artificial Intelligence and Technology in Sofia;
  - Qwen3 with 4 billion parameters, used only as a teacher.
- Hardware. The Kaggle platform with two NVIDIA T4 graphics processing units.
- Pipeline. Four notebooks:
  1. synthetic data and teacher solutions;
  2. prompting;
  3. fine-tuning;
  4. evaluation and submission.

## Method

### Getting an answer from the model

- Program-of-thought. The prompt asks for one block of Python code that keeps numbers exact:
  - decimals and common fractions are written with Python's exact number types;
  - integer division and the remainder operator are used for quotient and remainder;
  - the final result is stored in a variable named answer.

  The program runs in a separate, isolated Python process with a five-second time limit. The answer is read back as an exact fraction and formatted the way the dataset expects: an integer, a common fraction, or a decimal with a comma when the problem itself uses decimal commas.
- Chain-of-thought. Step-by-step reasoning in Ukrainian that ends with a line starting with the Ukrainian word for "answer". The number after the last such word is taken as the answer.
- Fallback. When a program crashes or produces nothing, the chain-of-thought answer is used instead.

### Prompting strategies

We compared eight strategies:

- answer only, with no reasoning;
- zero-shot chain-of-thought, meaning no examples in the prompt;
- plan first, then solve;
- zero-shot program-of-thought;
- few-shot chain-of-thought and few-shot program-of-thought: the prompt includes three worked examples of the same skill, taken from verified teacher solutions on the training part;
- self-consistency: few-shot program-of-thought sampled eight times at temperature 0.7, with a majority vote over the answers;
- zero-shot program-of-thought with zero-shot chain-of-thought as the fallback.

Apart from self-consistency, the model always picks the most likely next token, so generation is deterministic.

### Teacher data: distillation from Qwen3

- Qwen3, with its thinking mode switched off and temperature 0.7, solved every training problem twice as a program and twice as text reasoning.
- Each solution was checked against the reference answer, and only correct ones were kept.
- Teacher accuracy per sample was 95.8 percent for programs and 96.1 percent for text reasoning.

### Synthetic data

We wrote a rule-based generator in plain Python, with one function for each of the 29 skills in the dataset. Each function:

1. draws random numbers within sensible limits;
2. fills one of several Ukrainian sentence templates;
3. computes the exact answer itself.

Example of a generated problem: «Автобус проїхав 222 км за 6 год. Знайди його швидкість у км/год.» ("A bus travelled 222 kilometres in 6 hours. Find its speed in kilometres per hour."). The answer is 37.

- Size. 150 problems per skill. For the 9 skills where the models were weakest on validation, there are twice as many, 300 each. That gives 5,700 problems in total, with random seed 2026.
- Protection against leakage. Any problem whose text matches a validation or test problem is dropped.
- Verification. Qwen3 wrote one program per problem, and a program was kept only if its result matched the generator's answer. 5,417 of 5,700 passed, which is 95.0 percent.

### Fine-tuning

- Method. Supervised fine-tuning of MamayLM with low-rank adaptation, using the Unsloth library. The adapter rank is 16 and the scaling factor is 16. Adapters are applied to all attention layers and all feed-forward layers.
- Training. Two passes over the data, learning rate 0.0002 with a cosine schedule, 16 examples per optimisation step, and the Adam optimiser with weight decay in its memory-saving 8-bit version.
- Loss. Computed only on the tokens of the model's answer, not on the problem text.
- Data. Only verified programs, at most two per problem, in two variants:
  - the train-only model: 2,303 examples from the training part of the competition data;
  - the full model: 7,720 examples, the same 2,303 plus 5,417 synthetic ones.

## Results

### Validation accuracy

Base Gemma 3:

- answer only: 0.670;
- zero-shot chain-of-thought: 0.856;
- zero-shot program-of-thought: 0.902;
- zero-shot program-of-thought with chain-of-thought fallback: 0.944;
- few-shot chain-of-thought: 0.941;
- few-shot program-of-thought: 0.984.

Base MamayLM:

- answer only: 0.729;
- plan first, then solve: 0.840;
- zero-shot chain-of-thought: 0.876;
- zero-shot program-of-thought: 0.801;
- zero-shot program-of-thought with chain-of-thought fallback: 0.899;
- few-shot chain-of-thought: 0.941;
- few-shot program-of-thought: 0.994;
- self-consistency: 0.997.

MamayLM after fine-tuning, zero-shot program-of-thought:

- train-only model: 0.990;
- full model: 0.987.

![Validation accuracy per skill and per run. Yellow means 1.0, dark means 0.5 or lower.](images/per_skill.png)

### Observations

1. Writing code beats reasoning in text. For every model, the best program-of-thought result is clearly ahead of the best chain-of-thought result: 0.994 against 0.941 for MamayLM with examples. The model only has to set up the computation, and Python does the arithmetic.
2. Zero-shot program-of-thought is limited by format, not by mathematics. Base MamayLM left 34 of 306 problems with no answer in this mode. Typical failures:
   - importing the greatest common divisor function from the fractions module, where it was removed in Python 3.9. The program crashes. This caused 19 of the 34 empty answers, all in the greatest common divisor and least common multiple skills;
   - printing the result instead of storing it in the answer variable. This caused half of the failures on motion problems.

   The skills hit hardest were greatest common divisor and least common multiple (0 percent each), motion problems (33 percent) and division with remainder (50 percent). The chain-of-thought fallback recovers part of this, raising accuracy to 0.899.
3. Examples in the prompt fix the format. Three examples of the same skill raise MamayLM program-of-thought from 0.801 to 0.994. Self-consistency adds a little more (0.997), at eight times the generation cost.
4. Gemma compared with MamayLM. Without examples, Gemma follows the program format better (0.902 against 0.801). With examples, MamayLM is slightly stronger on every strategy. We chose MamayLM as the base for fine-tuning.
5. Distillation removes the need for examples. After fine-tuning, plain zero-shot program-of-thought reaches 0.990 with no empty answers. That is 19 points more than the same base model with the same strategy. It matches prompting with examples and self-consistency, while using a short prompt and a single sample. On the test set, the fine-tuned submission scored 0.995, against 0.880 for the prompting submission with the same inference setup.
6. Synthetic data had no measurable effect. The full model (0.987) and the train-only model (0.990) differ by one problem out of 306, which is within noise. The training part alone is already enough to learn the format. Template problems are simpler and less varied than the real ones, so they add little new information.

### Remaining errors

- The train-only model makes 3 errors on validation, all on multiplying and dividing decimals by 10, 100 or 1000. The correct answer is not a whole number, for example 69/5, but the program used integer division and returned 13. The prompt says to use integer division for the Ukrainian term «неповна частка» (incomplete quotient), and the model over-applies that rule.
- The full model makes the same mistakes and additionally fails one percentage problem and one length-conversion problem.

## Checks

### Data leakage

- Protection in the code:
  - Validation problems are excluded from teacher generation, from in-prompt examples and from training: first by the split itself, and again by comparing problem texts right before training.
  - Synthetic problems that match a validation or test problem are removed.
  - Test answers are never available to us.
- Check on the final files. After normalising letter case, whitespace and apostrophes, we compared all problem texts in the training data (teacher solutions plus synthetic problems) with validation and test. There were 0 matches with validation and 0 with test.
- Remaining caveat. The generator templates follow the skill list and style of the training data. The synthetic problems are therefore similar in style to test problems, although none is identical.
- Consistency. Validation and test agree closely: 0.899 against 0.880 for prompting, and 0.987 against 0.995 for the fine-tuned model. We see no sign of overfitting to validation.

### Gemma 3 and 16-bit floating point

Gemma 3 can overflow in the standard 16-bit floating-point format.

- Inference. Gemma and MamayLM run in the 16-bit "brain floating point" format, which has the same numeric range as 32-bit floats and so does not overflow. Only Qwen3 runs in the standard 16-bit format, because it does not have this problem.
- Training. Fine-tuning uses the Unsloth library, which handles Gemma 3 on T4 graphics processors.
- Monitoring. Empty predictions are counted for every run. The fine-tuned model had no empty answers on validation and none on test after the fallback.

## Bonus

- Distillation from Qwen3 into MamayLM. Verified Qwen3 programs were used to train MamayLM. Effect on validation: zero-shot program-of-thought goes from 0.801 to 0.990. The test score goes from 0.880 to 0.995.
- Synthetic training data with verified answers. Generated by our own code and checked by running the teacher's programs. The measured effect on validation is −0.003, which means no effect.

## Limitations

- The prompting submission used zero-shot program-of-thought with a chain-of-thought fallback. Few-shot program-of-thought and self-consistency reach 0.994 to 0.997 on validation and would probably have scored much closer to the fine-tuned model on test.
- With about 10 validation problems per skill, per-skill numbers are noisy: a single problem changes the result by about 10 points.
- The synthetic generator covers each skill with only a few templates. Multi-step problems, or rephrasing the templates with a language model, would make the synthetic data more useful.
- Kaggle's T4 graphics processors have no fast support for the 16-bit brain floating-point format, and the standard generation function of the Hugging Face Transformers library is slow. A full test pass takes several hours, which limited how many configurations we could evaluate on test.

## Reproducibility

The file HOW_TO_RUN.md in the repository lists the notebooks and their inputs. Each notebook clones this repository and takes the outputs of the previous notebook as input. Test predictions are saved in parts of 128 problems, so a run that is cut off resumes where it stopped.
