"""Answer parser, voting and metrics."""
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import pandas as pd
from scipy.stats import binomtest

# Space-separated thousands ("466 000") are tried first, then a plain number or an a/b fraction.
NUM = re.compile(
    r"[-−–]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?(?!\d)"
    r"|[-−–]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?"
)
FRAC = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")


def normalize(s):
    """First number in the string, in competition format: '0.5', '4/9', '600', '-3'. None if there is no number."""
    if s is None:
        return None
    s = FRAC.sub(r"\1/\2", str(s))
    m = NUM.search(s)
    if not m:
        return None
    t = re.sub(r"[\s\u00a0\u202f]", "", m.group()).replace("−", "-").replace("–", "-").replace(",", ".")
    try:
        if "/" in t:
            n, d = t.split("/")
            if Decimal(d) == 0:
                return None
            f = Fraction(Decimal(n)) / Fraction(Decimal(d))
            return str(f)  # fraction in lowest terms, or an integer if the denominator is 1
        d = Decimal(t)
    except (InvalidOperation, ValueError):
        return None
    return "0" if d == 0 else format(d.normalize(), "f")


def extract_answer(text):
    """Returns (raw answer, method). Method None means a parse error."""
    text = text or ""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxed:
        return boxed[-1], "boxed"
    marks = re.findall(r"(?:Відповідь|Answer)\s*[:：]\s*\**\s*([^\n]+)", text, re.I)
    marks = [m for m in marks if normalize(m) is not None]
    if marks:
        return marks[-1], "marker"
    nums = NUM.findall(text)
    if nums:
        return nums[-1], "last_number"
    return None, None


def parse(text):
    raw, how = extract_answer(text)
    pred = normalize(raw)
    return pred, (pred is None)


def vote(preds):
    """Majority among non-empty answers; ties go to the answer that appeared first."""
    preds = [p for p in preds if p is not None]
    if not preds:
        return None
    c = Counter(preds)
    best = max(c.values())
    return next(p for p in preds if c[p] == best)


INT_DIV = re.compile(r"(?<![\d,])\d+\s*:\s*10+\b")  # integer : 10^k, e.g. "926 : 1000"


def wants_fraction(skill, statement):
    """Per train: a/b fractions only in F-MIXED and in D-MUL10 when an integer is divided; everything else is decimal."""
    return skill == "F-MIXED" or (skill == "D-MUL10" and bool(INT_DIV.search(statement)))


def to_format(pred, skill, statement):
    """Converts a normalized answer to the form (fraction or decimal) the competition expects."""
    if pred is None:
        return None
    f = Fraction(pred)
    if f.denominator == 1 or wants_fraction(skill, statement):
        return str(f)
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:  # non-terminating decimal (1/3): keep the fraction
        return str(f)
    return normalize(str(Decimal(f.numerator) / Decimal(f.denominator)))


def same(pred, gold):
    # Competition metric is an exact string match in canonical format: 0.5 != 1/2.
    return pred is not None and pred == gold


def answer_type(a):
    return "fraction" if "/" in a else "decimal" if "." in a else "int"


def score(df, gold):
    """df: id, pred (+ parse_error, finish_reason, exec_ok). gold: train with an answer column."""
    d = df.merge(gold[["id", "skill", "answer"]], on="id", how="left")
    d["correct"] = [same(p, g) for p, g in zip(d.pred, d.answer)]
    d["answer_type"] = d.answer.map(answer_type)
    return d


def summary(d):
    out = {"n": len(d), "acc": d.correct.mean()}
    if "parse_error" in d:
        out["parse_err"] = d.parse_error.mean()
    if "finish_reason" in d:
        out["truncated"] = (d.finish_reason == "length").mean()
    if "exec_ok" in d:
        out["exec_err"] = (~d.exec_ok).mean()
        out["cot_fallback"] = d.fallback.mean()
    return out


def by(d, col):
    return d.groupby(col).correct.agg(["mean", "size"]).sort_values("mean")


def compare(a, b):
    """Paired comparison of two scored runs on the same IDs (exact McNemar)."""
    m = a[["id", "correct"]].merge(b[["id", "correct"]], on="id", suffixes=("_a", "_b"))
    fixed = int((~m.correct_a & m.correct_b).sum())   # a wrong, b fixed it
    broken = int((m.correct_a & ~m.correct_b).sum())  # a right, b broke it
    p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
    return {"n": len(m), "acc_a": m.correct_a.mean(), "acc_b": m.correct_b.mean(),
            "fixed": fixed, "broken": broken, "mcnemar_p": p}


def sc_curve(samples, gold, ns=(1, 3, 5, 10)):
    """samples: id, sample, pred. Voting accuracy over the first N samples."""
    s = samples.sort_values(["id", "sample"])
    rows = []
    for n in ns:
        v = s[s["sample"] < n].groupby("id").pred.apply(lambda x: vote(list(x))).reset_index()
        rows.append({"N": n, "acc": score(v, gold).correct.mean()})
    return pd.DataFrame(rows)
