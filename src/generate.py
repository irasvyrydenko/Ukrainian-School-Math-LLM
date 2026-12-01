import json
import os
import time
from datetime import datetime

import torch
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

from prompts import STRATEGIES, render

# Without internet on Kaggle, use model paths under /kaggle/input/...
MODELS = {
    "gemma-3-4b": "google/gemma-3-4b-it",  # multilingual
    "mamaylm-4b": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",  # same model, further trained on Ukrainian
}


def _dtype():
    # Gemma 3 overflows in fp16, so bf16 where it is native (A100/L4/H100), otherwise fp32 (T4/P100).
    try:
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
    except TypeError:  # old torch without including_emulation
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32


DTYPE = _dtype() if torch.cuda.is_available() else torch.float32  # same for both models


def load_model(name):
    path = MODELS[name]
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Both models are multimodal Gemma 3; the vision part is unused, we feed text only.
    model = Gemma3ForConditionalGeneration.from_pretrained(path, torch_dtype=DTYPE, device_map="auto").eval()
    return model, tok


def _done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(l)["id"] for l in f if l.strip()}


def generate(model, tok, model_name, strategy, tasks, out_path, pool=None, n_samples=1,
             temperature=0.7, top_p=0.95, max_new_tokens=512, batch_size=8, seed=42):
    """Greedy if n_samples == 1, otherwise sampling (self-consistency).
    strategy is a key of STRATEGIES; for self-consistency pass the best strategy and n_samples > 1."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    todo = tasks[~tasks.id.isin(_done_ids(out_path))]
    sampling = n_samples > 1
    params = {"n_samples": n_samples, "max_new_tokens": max_new_tokens, "dtype": str(DTYPE),
              **({"temperature": temperature, "top_p": top_p, "seed": seed} if sampling else {"greedy": True})}
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    torch.manual_seed(seed)
    start = datetime.now().isoformat()

    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch_size):
            batch = todo.iloc[i:i + batch_size]
            texts = [render(tok, STRATEGIES[strategy](t, pool=pool)) for t in batch.itertuples()]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sampling,
                                     temperature=temperature if sampling else None,
                                     top_p=top_p if sampling else None, top_k=None,
                                     num_return_sequences=n_samples, pad_token_id=tok.pad_token_id)
            sec = (time.time() - t0) / len(batch)
            gen = out[:, enc.input_ids.shape[1]:].tolist()
            for j, ids in enumerate(gen):
                stop = next((k for k, t in enumerate(ids) if t in eos), None)
                row = {"id": batch.id.iloc[j // n_samples], "sample": j % n_samples,
                       "model": model_name, "strategy": strategy, "params": params,
                       "raw": tok.decode(ids[:stop], skip_special_tokens=True),
                       "n_tokens": len(ids) if stop is None else stop + 1,
                       "finish_reason": "length" if stop is None else "stop", "sec_per_task": sec}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    with open(os.path.join(os.path.dirname(out_path) or ".", "runs_meta.jsonl"), "a") as f:
        f.write(json.dumps({"file": out_path, "start": start, "end": datetime.now().isoformat(),
                            "n_new": len(todo)}) + "\n")
