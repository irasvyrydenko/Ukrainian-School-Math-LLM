"""Final submission: SFT answers, with base MamayLM's tool code for the skills where it scored 1.00 on val.

    python vllm_generate.py --model mamaylm-4b --strategy tool --split test --splits ../work/splits.json \
        --max-new-tokens 384 --out ../work/runs/mamaylm-4b__tool__test.jsonl
    python submit_sft_tool.py --sft ../work/submission_sft_v1.csv --tool ../work/runs/mamaylm-4b__tool__test.jsonl \
        --out ../work/submission_sft_v1_tool.csv

Runs the model's code (run_code): use Linux, where it runs without network.
"""
import argparse

import pandas as pd

import data
import evaluate as ev
import run_code

TOOL_SKILLS = ["AVG", "MOTION", "N-DIV-MULTI", "N-DIVTEST", "N-GCD", "N-MUL-MULTI", "N-SUB-MULTI"]  # tool = 1.00 on val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="submission CSV of the SFT model")
    ap.add_argument("--tool", required=True, help="tool-strategy run on test, jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    _, test, sample_sub = data.load()
    sub = pd.read_csv(a.sft, dtype=str, keep_default_na=False)
    assert (sub.id.values == sample_sub.id.values).all(), "SFT submission is not in sample order"

    info = test.set_index("id")
    raw = pd.read_json(a.tool, lines=True, dtype={"id": str}).drop_duplicates("id")
    raw = raw[raw.id.map(info.skill).isin(TOOL_SKILLS)]
    res = run_code.solve(raw, raw.iloc[:0])  # no CoT fallback: rows without a number keep the SFT answer
    res = res[~res.fallback]
    res["answer"] = [ev.to_format(p, info.skill[i], info.statement[i]) for i, p in zip(res.id, res.pred)]
    print(f"tool tasks {len(raw)}, code gave a number {len(res)}, kept SFT {len(raw) - len(res)}")

    new = sub.set_index("id")
    changed = (new.loc[res.id, "answer"].values != res.answer.values).sum()
    new.loc[res.id, "answer"] = res.answer.values
    new = new.reset_index()
    assert len(new) == len(sample_sub) and list(new.columns) == ["id", "answer"] and (new.answer != "").all()
    new.to_csv(a.out, index=False)
    print(f"answers changed vs SFT: {changed}; saved {a.out}")


if __name__ == "__main__":
    main()
