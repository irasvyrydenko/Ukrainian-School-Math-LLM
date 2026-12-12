"""LoRA SFT of a student model on teacher solutions (teacher.py output), then merge for vLLM.

    python train_sft.py --sft ../work/teacher/sft.jsonl --splits ../work/splits.json --out ../work/sft-v1

Writes out/adapter (LoRA weights), out/merged (full model for vLLM / Hugging Face) and
out/log.json (losses and settings, for the report and the model card). Evaluate on val with:
    python vllm_generate.py --model ../work/sft-v1/merged --strategy cot --split val ...
"""
import argparse
import json
import os
import random


def holdout(ids, frac, seed=42):
    """Task ids for early-stopping eval. By task, so both solutions of one task stay on the same side."""
    ids = sorted(set(ids))
    return set(random.Random(seed).sample(ids, max(1, round(len(ids) * frac))))


def to_prompt_completion(row):
    # TRL computes the loss only on the completion: the student does not learn to repeat the task.
    return {"prompt": row["messages"][:-1], "completion": row["messages"][-1:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="mamaylm-4b", help="key of generate.MODELS or HF id")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    # heavy imports here: the helpers above are tested without a GPU
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoProcessor, AutoTokenizer, Gemma3ForConditionalGeneration
    from trl import SFTConfig, SFTTrainer

    from generate import MODELS

    with open(a.sft, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    with open(a.splits) as f:
        val = set(json.load(f)["val"])
    assert not {r["id"] for r in rows} & val, "val tasks in the SFT data"

    held = holdout([r["id"] for r in rows], a.eval_frac, a.seed)
    to_ds = lambda rs: Dataset.from_list([to_prompt_completion(r) for r in rs])
    train_ds = to_ds([r for r in rows if r["id"] not in held])
    eval_ds = to_ds([r for r in rows if r["id"] in held])
    print(f"train {len(train_ds)} examples, eval {len(eval_ds)} ({len(held)} tasks)")

    path = MODELS.get(a.student, a.student)
    tok = AutoTokenizer.from_pretrained(path)
    model = Gemma3ForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16)

    lora = LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        # text decoder only: the vision tower is never used
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    )
    cfg = SFTConfig(
        output_dir=f"{a.out}/checkpoints", num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, max_length=a.max_len,
        # transformers 5 dropped warmup_ratio: a float < 1 in warmup_steps is the ratio
        lr_scheduler_type="cosine", warmup_steps=0.05, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=10, report_to="none", seed=a.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tok, peft_config=lora)
    trainer.train()

    trainer.model.save_pretrained(f"{a.out}/adapter")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{a.out}/merged", safe_serialization=True)
    # vLLM loads Gemma 3 with its processor files, so save them next to the weights
    AutoProcessor.from_pretrained(path).save_pretrained(f"{a.out}/merged")
    tok.save_pretrained(f"{a.out}/merged")

    with open(f"{a.out}/log.json", "w") as f:
        json.dump({"args": vars(a), "base_model": path, "n_train": len(train_ds), "n_eval": len(eval_ds),
                   "log_history": trainer.state.log_history}, f, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
