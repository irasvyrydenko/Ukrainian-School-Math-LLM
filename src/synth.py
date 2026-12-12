"""Own synthetic tasks for the weakest skills (N-ROUND, N-LCM); the answer is computed here, so it is always right.

    python synth.py --n 200 --out ../work/synth_tasks.csv

The CSV has train.csv's columns, so teacher.py can solve it with --tasks. Statements that occur in
train.csv or test.csv are dropped: no synthetic task duplicates a real one.
"""
import argparse
import math
import random

import pandas as pd

import data

PLACES = {10: "десятків", 100: "сотень", 1000: "тисяч"}
TITLES = {"N-ROUND": "Округлення натуральних чисел", "N-LCM": "Найменше спільне кратне"}


def n_round(rng):
    """Round n to tens/hundreds/thousands; half of the tasks hit the slips: first dropped digit 4 or 5, or a 9 carry."""
    p = rng.choice(list(PLACES))
    q = rng.randint(1, 999_999 // p)  # kept part: n has up to 6 digits
    if rng.random() < 0.4:
        q = q // 10 * 10 + 9  # ...9 before the place: rounding up carries
    first = rng.choice([4, 5]) if rng.random() < 0.5 else rng.randint(0, 9)
    rest = rng.randrange(p // 10) if p > 10 else 0
    n = q * p + first * (p // 10) + rest
    return f"Округли число {n} до {PLACES[p]}.", str((q + (first >= 5)) * p)


def n_lcm(rng):
    """lcm of two numbers up to 99; most share a factor, where the slip is to answer a * b or stop too early."""
    while True:
        a, b = rng.randint(4, 99), rng.randint(4, 99)
        if a != b and (math.gcd(a, b) > 1 or rng.random() < 0.2):
            break
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", str(math.lcm(a, b))


GEN = {"N-ROUND": n_round, "N-LCM": n_lcm}


def make(n, seed=0, exclude=()):
    rng, seen, rows = random.Random(seed), set(exclude), []
    for skill, gen in GEN.items():
        while sum(r["skill"] == skill for r in rows) < n:
            s, ans = gen(rng)
            if s not in seen:
                seen.add(s)
                rows.append({"id": f"syn-{skill}-{len(rows):04d}", "skill": skill, "skill_title": TITLES[skill],
                             "statement": s, "answer": ans, "steps": "", "hints": "[]", "typical_errors": ""})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="tasks per skill")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train, test, _ = data.load()
    df = make(a.n, a.seed, set(train.statement) | set(test.statement))
    df.to_csv(a.out, index=False)
    print(df.skill.value_counts().to_dict(), "->", a.out)
    print(df.groupby("skill").head(3)[["statement", "answer"]].to_string(index=False))


if __name__ == "__main__":
    main()
