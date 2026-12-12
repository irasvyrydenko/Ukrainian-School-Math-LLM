"""Teacher solutions for LoRA SFT: N sampled CoT solutions per train task (pool + dev only, never val),
only the ones with the right answer are kept.

    python teacher.py --splits ../work/splits.json --out ../work/teacher/raw.jsonl --sft ../work/teacher/sft.jsonl
    python teacher.py --splits ../work/splits.json --tasks ../work/synth_tasks.csv --per-task 1 \
        --out ../work/teacher/synth_raw.jsonl --sft ../work/teacher/synth_sft.jsonl

Tasks the teacher never solves get a second round with the task's hints in the prompt; their SFT example
still uses the plain prompt, since the student sees no hints at test time. raw.jsonl keeps the wrong
samples too (pred, correct=False): they can become DPO rejected responses. Resumable: rerun to continue.
"""
import argparse
import json
import os
import re

import pandas as pd

import data
from evaluate import extract_answer, normalize, to_format
from prompts import cot, render

MARK = re.compile(r"(?:\*\*)?(?:Відповідь|Answer)\s*[:：]", re.I)


def prompt(task, hinted=False):
    msgs = cot(task)
    if hinted:
        msgs[0]["content"] += "\n\nПідказки: " + " ".join(json.loads(task.hints))
    return msgs


def grade(raw, task):
    """(pred in competition format, solution) where solution is None if the answer is wrong.
    The solution ends with 'Відповідь: <gold>', so the student learns the exact answer format."""
    ans, how = extract_answer(raw)
    pred = to_format(normalize(ans), task.skill, task.statement)
    if how != "marker" or pred != task.answer:
        return pred, None
    last = list(MARK.finditer(raw))[-1]
    return pred, f"{raw[:last.start()].rstrip()}\nВідповідь: {task.answer}".lstrip()


def select(rows, per_task=2):
    """Up to per_task distinct correct solutions per task, plain-prompt rounds first, then shortest:
    long step-by-step procedures give the 4B student more places to slip."""
    ok = rows[rows.correct].assign(n=lambda d: d.solution.str.len())
    ok = ok.sort_values(["id", "hinted", "n", "sample"]).drop_duplicates(["id", "solution"])
    return ok.groupby("id").head(per_task).drop(columns="n")


def _read(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=["id", "hinted", "correct"])
    return pd.read_json(path, lines=True, dtype={"id": str})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="google/gemma-3-27b-it",
                    help="HF id; 27B in bf16 needs ~60 GB: one 80 GB GPU or two 48 GB")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True, help="all samples, jsonl")
    ap.add_argument("--sft", required=True, help="selected chat examples, jsonl")
    ap.add_argument("--tasks", help="CSV with train.csv columns (synth.py) to solve instead of pool + dev")
    ap.add_argument("--n", type=int, default=6, help="samples per task")
    ap.add_argument("--per-task", type=int, default=2, help="max correct solutions per task in sft")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    a = ap.parse_args()

    import torch  # heavy imports here: the helpers above are tested without a GPU
    from vllm import LLM, SamplingParams

    train, _, _ = data.load()
    with open(a.splits) as f:
        s = json.load(f)
    tasks = (pd.read_csv(a.tasks, dtype=str, keep_default_na=False) if a.tasks
             else train[train.id.isin(s["pool"] + s["dev"])])
    val = train[train.id.isin(s["val"])]
    assert not set(tasks.id) & set(val.id) and not set(tasks.statement) & set(val.statement), "val leaked"

    llm = LLM(a.teacher, dtype="bfloat16", tensor_parallel_size=max(torch.cuda.device_count(), 1),
              max_model_len=4096, limit_mm_per_prompt={"image": 0}, seed=42)
    tok = llm.get_tokenizer()
    sampling = SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95, max_tokens=a.max_new_tokens, seed=42)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    for hinted in (False, True):
        rows = _read(a.out)
        skip = set(rows.id[rows.hinted == hinted])
        if hinted:  # second round only for tasks still unsolved that have hints
            skip |= set(rows.id[rows.correct.astype(bool)])
        todo = tasks[~tasks.id.isin(skip)]
        if hinted:
            todo = todo[todo.hints.map(lambda h: bool(h) and json.loads(h) != [])]
        print(f"round hinted={hinted}: {len(todo)} tasks")
        with open(a.out, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), 256):
                batch = todo.iloc[i:i + 256]
                prompts = [{"prompt_token_ids": tok(render(tok, prompt(t, hinted)), add_special_tokens=False).input_ids}
                           for t in batch.itertuples()]
                for t, o in zip(batch.itertuples(), llm.generate(prompts, sampling)):
                    for k, c in enumerate(o.outputs):
                        pred, sol = grade(c.text, t) if c.finish_reason != "length" else (None, None)
                        f.write(json.dumps({"id": t.id, "sample": k, "hinted": hinted, "raw": c.text,
                                            "finish_reason": c.finish_reason, "pred": pred,
                                            "correct": sol is not None, "solution": sol}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {i + len(batch)}/{len(todo)}", flush=True)

    rows = _read(a.out)
    rows["correct"] = rows.correct.astype(bool)
    best = select(rows, a.per_task).merge(tasks, on="id")
    with open(a.sft, "w", encoding="utf-8") as f:
        for r in best.itertuples():
            msgs = cot(r) + [{"role": "assistant", "content": r.solution}]
            f.write(json.dumps({"id": r.id, "skill": r.skill, "messages": msgs}, ensure_ascii=False) + "\n")

    solved = tasks.id.isin(best.id)
    print(f"sample accuracy {rows.correct.mean():.2f}; tasks solved {solved.mean():.2f} "
          f"({solved.sum()}/{len(tasks)}); sft examples {len(best)}")
    print("least solved skills:", tasks.assign(ok=solved).groupby("skill").ok.mean().nsmallest(5).round(2).to_dict())


if __name__ == "__main__":
    main()
