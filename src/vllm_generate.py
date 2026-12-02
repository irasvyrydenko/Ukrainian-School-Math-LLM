"""Greedy generation on test.csv with vLLM. Writes the same JSONL as generate.generate (resumable).

Run as a separate process so vLLM gets a clean GPU:
    python vllm_generate.py --model gemma-3-4b --strategy cot --out runs/gemma-3-4b__cot__test.jsonl --splits splits.json
"""
import argparse
import json
import os
import time
from datetime import datetime

import torch
from vllm import LLM, SamplingParams

import data
from generate import DTYPE, MODELS, _done_ids
from prompts import STRATEGIES, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--strategy", required=True, choices=list(STRATEGIES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", required=True, help="splits.json; few-shot examples come from pool only")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--dtype", default=str(DTYPE).removeprefix("torch."), help="same precision as the HF runs by default")
    ap.add_argument("--chunk", type=int, default=512, help="tasks per vLLM call; results are saved after each chunk")
    a = ap.parse_args()

    train, test, _ = data.load()
    with open(a.splits) as f:
        pool = train[train.id.isin(json.load(f)["pool"])]
    todo = test[~test.id.isin(_done_ids(a.out))]
    print(f"{a.model} / {a.strategy}: {len(todo)} of {len(test)} test tasks to do")
    if todo.empty:
        return

    llm = LLM(MODELS[a.model], dtype=a.dtype, tensor_parallel_size=max(torch.cuda.device_count(), 1),
              max_model_len=4096, limit_mm_per_prompt={"image": 0}, seed=42)
    tok = llm.get_tokenizer()
    sampling = SamplingParams(temperature=0, max_tokens=a.max_new_tokens)
    params = {"n_samples": 1, "max_new_tokens": a.max_new_tokens, "dtype": a.dtype, "greedy": True, "engine": "vllm"}
    start = datetime.now().isoformat()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.chunk):
            batch = todo.iloc[i:i + a.chunk]
            # Chat template already adds <bos>, so tokenize without special tokens (as in generate.py).
            prompts = [{"prompt_token_ids": tok(render(tok, STRATEGIES[a.strategy](t, pool=pool)),
                                                add_special_tokens=False).input_ids}
                       for t in batch.itertuples()]
            t0 = time.time()
            outs = llm.generate(prompts, sampling)  # outputs keep the input order
            sec = (time.time() - t0) / len(batch)
            for task_id, o in zip(batch.id, outs):
                c = o.outputs[0]
                row = {"id": task_id, "sample": 0, "model": a.model, "strategy": a.strategy, "params": params,
                       "raw": c.text, "n_tokens": len(c.token_ids),
                       "finish_reason": "length" if c.finish_reason == "length" else "stop", "sec_per_task": sec}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + len(batch)}/{len(todo)} done, {sec:.2f} s/task")

    with open(os.path.join(os.path.dirname(a.out) or ".", "runs_meta.jsonl"), "a") as f:
        f.write(json.dumps({"file": a.out, "start": start, "end": datetime.now().isoformat(),
                            "n_new": len(todo), "engine": "vllm"}) + "\n")


if __name__ == "__main__":
    main()
