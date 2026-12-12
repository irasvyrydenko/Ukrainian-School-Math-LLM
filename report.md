---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Iryna Svyrydenko
course: Artificial Intelligence · UCU
date: 2026-12-12
---
## Data split
I split the train dataset into validation data (60%) and training data (40%). I chose such a split because for my task especially in prompting part model doesn't need a lot of train data, but it needs a lot of validation data for evaluation. For inference and prompting part I also split the training data into 2 parts: development (dev: 305 examples) and pool (306 ex).
For finetuning part there is also enough data as teacher solves each problem 6 times and keeps up to 2 distinct correct solutions per problem.

## Inference and prompting
I tried 5 prompt strategies:
- **zero_shot**: answer only, 32 max tokens
- **cot**: solve step by step, then `Відповідь: <число>`; 384 max tokens
- **few_shot**: 3 solved examples from pool (same skill first) before the problem; 384 max tokens
- **plan_then_solve**: first state what is given and make a plan, then execute it; 512 max tokens
- **tool**: write a Python program that prints the answer; the code is executed; 384 max tokens

Dev was used to debug the prompts; pool is only the source of few-shot examples.

The accuracies of all prompt strategies for both Gemma3-4B and MamayLM (overall and per skill) are in the Appendix.
The best is MamayLM with CoT: 0.882, and 0.919 with self-consistency over 5 samples.

### Typical errors
Both Gemma3 and MamayLM have problems with calculations and long procedures.
Here are some examples of errors from the skills which showed the smallest accuracy:
- **zero_shot**: 32 tokens are not enough to compute, so the model guesses
- **cot**: model adds fraction digits as integers, answers a different question than asked, loops (repeats the same line until the token limit is reached)
- **few_shot**: model copies from the pool data the example format, not the solution
- **plan_then_solve**: the plan is right, but the execution is wrong: for GCD it takes the common prime factors without their powers (63, 81 → 3 instead of 9), in column subtraction it forgets the borrow
- **tool**: wrong code: float inside `Fraction` (a huge binary fraction instead of 3.08), wrong formula

## Fine-tuning
I fine-tuned MamayLM with teacher Gemma3-27B.
I tried 4 different ways of fine-tuning. All are LoRA adapters with the same settings (r=16, alpha=32, 2 epochs, lr=2e-4, batch 16);
only the data differs. The examples are the teacher's correct solutions to the 611 train problems.

v1 is the best (see the table and the heatmap in the Appendix). Shorter solutions (v2) changed almost nothing. Synthetic data for two skills did not noticeably help those
skills and hurt others, mostly division with remainder and column subtraction; the more synthetic data, the worse.

### Datasets
**Base teacher data (shared by all versions).** The teacher, Gemma-3-27B-IT, solved the 611 train problems (29 skills, 6–24 problems per skill), 6 samples each at temperature 0.7: 3666 solutions, plus 54 in the hint round below, 3720 in total.
9 problems that the teacher never solved got a second round with the dataset's hints in the prompt; their examples still use the plain prompt, because the student sees no hints at test time. A solution is kept only if its
final answer matches the gold answer; 3625 of 3720 are correct (97.9% without hints).

- **sft-v1** (`work/teacher/sft.jsonl`): up to 2 distinct correct solutions per problem.
  1207 examples for all 611 problems; 15 problems have only one distinct solution. Median solution length 212 characters.
- **sft-v2** (`work/teacher/sft_short.jsonl`): the same 611 problems and also 1207 examples, but the 2
  **shortest** correct solutions are kept per problem. Median length 179 characters. The idea: fewer steps give
  the student fewer chances for an arithmetic slip.
- **sft-v3**: v1 + 399 synthetic examples. `src/synth.py` generated 400 problems, 200 per skill:
  - N-ROUND: round a number of up to 6 digits to tens, hundreds or thousands. About half of the problems are built
    to trigger the typical slips: the first dropped digit is 4 or 5, or rounding up carries through a 9.
  - N-LCM: the LCM of two numbers from 4 to 99, mostly with a common factor, so `a × b` is wrong.

  The answers are computed in Python. Statements that appear in train.csv or test.csv are removed. The teacher
  solved the problems with the same answer filter, which gave 399 examples, about 1606 examples in total.
- **sft-v4**: v1 + only 100 of the synthetic examples (50 N-ROUND, 50 N-LCM with numbers up to 60),
  about 1307 examples in total. Same idea as v3, with less synthetic data so the two skills do not dominate.

For each version, 10% of the problems (with all their examples) are held out to select the checkpoint by eval loss.

## Final pipeline

As the final pipeline I chose the ensemble of SFT v1, SFT v2 and base MamayLM (CoT): the most common answer wins, ties go to v1. For 7 skills (AVG, MOTION, N-DIV-MULTI, N-DIVTEST, N-GCD, N-MUL-MULTI, N-SUB-MULTI) on which tool usage showed accuracy 1.00, base MamayLM writes Python code, which is executed.
For N-DIVREM the tool prompt is extended by a coding tip written by me (not from the dataset): «Неповна частка — це a // b, остача — a % b. Не використовуй /».
If the code prints no number, the vote answer is kept.

Val accuracy: 0.998 (2 errors of 915), v1 alone 0.963.
The tool skills were chosen on val, so this estimate is optimistic. Answer sources and a comparison of all approaches
are in the Appendix.

## Bonus
### Distillation from Gemma3-27B
The teacher gets the same 611 train data with CoT prompt. For every problem it generates 6 solutions with such params: temperature=0.7, top-p=0.95, up to 768 tokens.
The next stage - rejection sampling: only correct solutions are kept, then up to 2 distinct per problem (in v2: the 2 shortest). In correct final solutions the answer is rewritten in canonical format. 
For the 9 problems the teacher never solved in 6 tries, it is given the dataset's hints in a second round of solution generation; the training prompt still has no hints.

### Synthetic data
I decided to generate synthetic data for 2 skills: N-ROUND, the weakest skill of base MamayLM with CoT (0.33), and N-LCM, which was weak with tool (0.50) and few_shot (0.62). Also they are easy to generate with exact answers. I added 399 synthetic examples in one case (v3) and 100 in the other (v4) to the sft-v1 dataset. The accuracy was lower than in plain sft-v1: v1 had already reached 0.97 / 0.96 on these skills, so there was little room to improve.

## Appendix
### Inference and prompting

| Strategy | Max tokens | Gemma3-4B | MamayLM-4B |
|---|---|---|---|
| zero_shot | 32 | 0.561 | 0.672 |
| cot | 384 | 0.779 | **0.882** |
| few_shot | 384 | 0.833 | 0.744 |
| plan_then_solve | 512 | **0.861** | 0.833 |
| tool | 384 | 0.789 | 0.762 |
| cot + self-consistency (5 samples, T=0.7) | 384 | – | **0.919** |

Val accuracy, 915 problems, greedy decoding unless noted.

![Accuracy by skill](work/heatmap_skills.png)

### Typical errors

One example per error type, taken from the weakest prompt × skill cells on val:

| Error type | Run | Problem | Model output | Gold |
|---|---|---|---|---|
| No room to compute (32 tokens) | MamayLM zero_shot | Середнє арифметичне чисел 16, 18, 23, 21 і 7 | `Відповідь: 18.5` | 17 |
| Copies the example format, skips the computation | MamayLM few_shot | Обчисли: 91 + 7 × 9 | `Проміжні результати: 72. Відповідь: 103` | 154 |
| Decimal parts added as integers | Gemma cot | Обчисли: 5,4 + 3,6 | `5 + 3 = 8; 4 + 6 = 10 → 8,10` | 9 |
| Unfinished rounding | MamayLM cot | Округли число 42092 до сотень | `42092 / 100 = 420,92 ≈ 421. Відповідь: 421` | 42100 |
| Answers a different question | MamayLM cot | Скороти дріб 81/99. Який знаменник має скорочений дріб? | `Відповідь: 9/11` | 11 |
| Repetition loop until the token limit | MamayLM cot | Округли число 592 до сотень | `592 поділити на 100, щоб отримати 5.` × 10… | 600 |
| Wrong code: float inside `Fraction` | MamayLM tool | Обчисли: 26,38 - 23,3 | `Fraction(26.38) - Fraction(23.3)` → a huge binary fraction | 3.08 |
| Wrong code: wrong formula | MamayLM tool | Площа квадрата 400 мм². Знайди сторону | `side_length = Fraction(area, 2)` → 200 | 20 |

### Finetuning

| Version | Data | Val acc |
|---|---|---|
| [sft-v1](https://huggingface.co/irenkadj/mamaylm-4b-ukr-math-sft-v1) | 1207 examples, up to 2 distinct correct solutions per problem | **0.963** |
| [sft-v2](https://huggingface.co/irenkadj/mamaylm-4b-ukr-math-sft-v2) | same problems, the shortest solutions chosen (median 212 → 179 chars) | 0.958 |
| sft-v3 | v1 + 399 own synthetic N-ROUND / N-LCM problems | 0.936 |
| sft-v4 | v1 + only 100 of them (50 + 50, LCM numbers ≤ 60) | 0.953 |

![Val accuracy per skill: base vs SFT](work/heatmap_sft.png)

### Final pipeline

| Answer source | Tasks | Wrong |
|---|---|---|
| tool (7 skills) | 245 | 0 |
| tool + tip (N-DIVREM) | 34 | 0 |
| vote | 636 | 2 |

![Overall val accuracy of every approach](work/accuracy_overview.png)

