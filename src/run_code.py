"""Runs model-written code (tool use only) in a separate process."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

from evaluate import normalize, parse

CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)

# Extra layer, not the main defense: the main one is unshare (separate network namespace) and a clean environment.
PRELUDE = """import socket as _s
class _NoNet(_s.socket):
    def __init__(self, *a, **k): raise OSError("network disabled")
_s.socket = _NoNet
del _s
"""


def extract_code(text):
    blocks = CODE.findall(text or "")
    return blocks[-1] if blocks else None


def _can_unshare():
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


UNSHARE = sys.platform.startswith("linux") and _can_unshare()


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))  # 1 GB of memory
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))  # files up to 1 MB


def run(code, timeout=10):
    """Returns {ok, out, error}. Empty temp dir as cwd, no environment variables (no secrets)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "main.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(PRELUDE + code)
        cmd = (["unshare", "-rn"] if UNSHARE else []) + [sys.executable, "-I", path]
        env = {"PATH": os.path.dirname(sys.executable), "HOME": d, "PYTHONIOENCODING": "utf-8"}
        if sys.platform == "win32":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        try:
            p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout,
                               preexec_fn=_limits if sys.platform != "win32" else None)
        except subprocess.TimeoutExpired:
            return {"ok": False, "out": "", "error": "timeout"}
        if p.returncode != 0:
            return {"ok": False, "out": p.stdout, "error": p.stderr.strip()[-500:]}
        return {"ok": True, "out": p.stdout, "error": ""}


def solve(tool_df, cot_df, timeout=10):
    """tool_df, cot_df: runs of the same model (id, raw). If the code gives no number, use the CoT answer."""
    cot_pred = dict(zip(cot_df.id, cot_df.raw.map(lambda r: parse(r)[0])))
    rows = []
    for r in tool_df.itertuples():
        code = extract_code(r.raw)
        res = run(code, timeout) if code else {"ok": False, "out": "", "error": "no code"}
        lines = [l for l in res["out"].splitlines() if l.strip()]
        pred = normalize(lines[-1]) if res["ok"] and lines else None
        if res["ok"] and pred is None:
            res = {**res, "ok": False, "error": "no number in output"}
        rows.append({"id": r.id, "exec_ok": res["ok"], "exec_out": res["out"][-200:],
                     "exec_error": res["error"], "fallback": pred is None,
                     "pred": pred if pred is not None else cot_pred.get(r.id)})
    d = pd.DataFrame(rows)
    d["parse_error"] = d.pred.isna()
    return d
