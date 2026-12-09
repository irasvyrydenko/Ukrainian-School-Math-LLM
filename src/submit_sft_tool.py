"""Final submission: SFT answers, with base MamayLM's tool code for the skills where it scored 1.00 on val.

    python vllm_generate.py --model mamaylm-4b --strategy tool --split test --splits ../work/splits.json \
        --max-new-tokens 384 --out ../work/runs/mamaylm-4b__tool__test.jsonl
    python submit_sft_tool.py --sft ../work/submission_sft_v1.csv --tool ../work/runs/mamaylm-4b__tool__test.jsonl \
        --out ../work/submission_sft_v1_tool.csv

Several --sft files (submission CSVs or CoT runs, jsonl) vote: the most common answer wins, ties go to the
earlier file. Val: v1 + v2 + base CoT, then tool, 0.996; with --tool-hints (N-DIVREM), 0.998.

Runs the model's code (run_code): use Linux, where it runs without network.
"""
import argparse
from collections import Counter

import pandas as pd

import data
import evaluate as ev
import run_code
from prompts import TOOL_HINTS

TOOL_SKILLS = ["AVG", "MOTION", "N-DIV-MULTI", "N-DIVTEST", "N-GCD", "N-MUL-MULTI", "N-SUB-MULTI"]  # tool = 1.00 on val


def answers(path, ids, info):
    """Answers in sample order; None where a CoT run gives no number."""
    if path.endswith(".jsonl"):
        d = pd.read_json(path, lines=True, dtype={"id": str}).drop_duplicates("id").set_index("id")
        return [ev.to_format(ev.parse(d.raw[i])[0], info.skill[i], info.statement[i]) if i in d.index else None
                for i in ids]
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert (d.id.values == ids).all(), f"{path} is not in sample order"
    return list(d.answer)


def vote(*preds):
    c = Counter(p for p in preds if p)
    return max(c, key=lambda p: (c[p], -preds.index(p))) if c else "0"  # ties: earlier file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, nargs="+", help="SFT submission CSVs or CoT runs (jsonl); several vote")
    ap.add_argument("--tool", required=True, help="tool-strategy run on test, jsonl")
    ap.add_argument("--tool-hints", help="tool_hints run on test, jsonl: answers the TOOL_HINTS skills")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    _, test, sample_sub = data.load()
    info = test.set_index("id")
    ids = sample_sub.id.values
    sub = pd.DataFrame({"id": ids, "answer": [vote(*p) for p in zip(*(answers(f, ids, info) for f in a.sft))]})

    new = sub.set_index("id")
    for path, skills in [(a.tool, TOOL_SKILLS), (a.tool_hints, list(TOOL_HINTS))]:
        if not path:
            continue
        raw = pd.read_json(path, lines=True, dtype={"id": str}).drop_duplicates("id")
        raw = raw[raw.id.map(info.skill).isin(skills)]
        res = run_code.solve(raw, raw.iloc[:0])  # no CoT fallback: rows without a number keep the SFT answer
        res = res[~res.fallback]
        res["answer"] = [ev.to_format(p, info.skill[i], info.statement[i]) for i, p in zip(res.id, res.pred)]
        changed = (new.loc[res.id, "answer"].values != res.answer.values).sum()
        new.loc[res.id, "answer"] = res.answer.values
        print(f"{path}: {len(raw)} tasks, code gave a number {len(res)}, answers changed {changed}")
    new = new.reset_index()
    assert len(new) == len(sample_sub) and list(new.columns) == ["id", "answer"] and (new.answer != "").all()
    new.to_csv(a.out, index=False)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
