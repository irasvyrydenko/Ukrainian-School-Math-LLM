---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
pipeline_tag: text-generation
language:
- uk
tags:
- base_model:adapter:INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
- lora
- sft
- transformers
- trl
- math
---

# MamayLM-4B · Ukrainian grade-5 math · LoRA SFT v2

A LoRA adapter for [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)
that solves grade-5 math word problems in Ukrainian step by step and ends with `Відповідь: <число>`.
Made for Homework 4 of the UCU Artificial Intelligence 2026 course.

## Results

Accuracy on a fixed validation split of 915 problems from the course's `train.csv` (exact match in the
competition's canonical answer format), greedy decoding:

| Model | Val accuracy |
|---|---|
| MamayLM-4B base, chain-of-thought prompt | 0.882 |
| MamayLM-4B + SFT v1 adapter ([irenkadj/mamaylm-4b-ukr-math-sft-v1](https://huggingface.co/irenkadj/mamaylm-4b-ukr-math-sft-v1)) | 0.963 |
| **MamayLM-4B + this adapter (v2)**, same prompt | **0.955** |

Compared with v1, v2 is better on GCD and multi-digit subtraction and worse on divisibility tests and decimal subtraction. Remaining errors are
arithmetic slips inside long step-by-step procedures (column subtraction, prime factorization for GCD) and
a few answers where greedy decoding falls into a repetition loop until the 512-token limit.

## Training data

- **Problems:** the course's `train.csv` without the validation split: 611 problems. Validation problems were
  never shown to the teacher or the student.
- **Teacher:** [google/gemma-3-27b-it](https://huggingface.co/google/gemma-3-27b-it), an open model, with the
  same Ukrainian chain-of-thought prompt as the student; 6 samples per problem, temperature 0.7, top-p 0.95,
  up to 768 new tokens (vLLM).
- **Filtering:** a sample is kept only if its final `Відповідь:` line matches the reference answer after
  normalization to the canonical format; the answer line is then rewritten in that format. Problems the
  teacher never solved got a second round with the dataset's hints added to the prompt; their training
  examples still use the plain prompt, since the student sees no hints at test time.
- **Selection (the only change from v1):** up to 2 distinct correct solutions per problem, plain-prompt samples first,
  then the **shortest** ones: long step-by-step procedures give the 4B student more places to slip
  (median solution length 212 → 179 characters). Teacher sample accuracy 0.97; every one of the
  611 problems got at least one correct solution: **1207 examples**.

No proprietary models were used to generate, label or solve the data.

## Training setup

- LoRA (PEFT): r = 16, alpha = 32, dropout 0.05, on q/k/v/o and gate/up/down projections of the text decoder
  (the vision tower is not trained).
- TRL `SFTTrainer`, prompt–completion format: loss on the solution only.
- 2 epochs, learning rate 2e-4, cosine schedule, 5% warmup, batch 4 × gradient accumulation 4, bf16,
  gradient checkpointing, max length 1024, seed 42.
- 10% of problems (122 examples) held out for checkpoint selection by eval loss: 1085 training examples.
  Final eval loss 0.110, eval token accuracy 0.963.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

base = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
tok = AutoTokenizer.from_pretrained(base)
model = Gemma3ForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "irenkadj/mamaylm-4b-ukr-math-sft-v2")

task = "Знайди неповну частку від ділення 260 на 12."
prompt = (f"{task}\n\nРозв'яжи задачу крок за кроком. В останньому рядку напиши «Відповідь: <число>». "
          "Лише число: ціле, десятковий дріб через крапку або звичайний нескоротний дріб a/b, без одиниць виміру.")
ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                              return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

Gemma 3 can overflow in float16: use bfloat16 or float32.

## Limitations

Trained and evaluated only on grade-5 problems of the course dataset. Long digit-by-digit procedures are the
weakest point; the course submission therefore lets the base model write Python code for pure-arithmetic skills.
