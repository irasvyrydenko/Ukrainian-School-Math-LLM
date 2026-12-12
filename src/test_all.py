import re
from fractions import Fraction

import pytest

from data import load, split
from evaluate import extract_answer, normalize, parse, same, to_format, vote
from run_code import run


@pytest.mark.parametrize("raw,exp", [
    ("3,5", "3.5"), ("3.50", "3.5"), ("007", "7"), ("2.000", "2"), ("-0", "0"), ("0.0", "0"),
    ("-12", "-12"), ("−12", "-12"), ("6/8", "3/4"), ("-2/4", "-1/2"), ("4/2", "2"), ("1/0", None),
    ("600 секунд", "600"), ("14,4 км/год", "14.4"), ("466 000 грн", "466000"),
    ("\\frac{4}{9}", "4/9"), ("$\\dfrac{1}{2}$", "1/2"), ("немає", None), ("0.4115", "0.4115"),
])
def test_normalize(raw, exp):
    assert normalize(raw) == exp


def test_extract():
    assert parse("Спочатку 2+3=5.\nВідповідь: 5 см")[0] == "5"
    assert parse("Відповідь: 2\n...\n**Відповідь:** 7")[0] == "7"
    assert parse("тому \\boxed{\\frac{3}{4}}")[0] == "3/4"
    assert extract_answer("рахуємо 3*4 = 12")[1] == "last_number"
    assert parse("не знаю") == (None, True)


def test_vote():
    assert vote(["1", "2", "2", None, None, None]) == "2"
    assert vote(["3", "1", "1", "3"]) == "3"  # tie: first in order wins
    assert vote([None]) is None


def test_same():
    assert same("1/2", "1/2") and not same("0.5", "1/2") and not same(None, "1")


def test_to_format():
    assert to_format("0.926", "D-MUL10", "Обчисли: 926 : 1000") == "463/500"
    assert to_format("463/500", "D-MUL10", "Обчисли: 48,76 : 1000") == "0.926"
    assert to_format("0.5", "F-MIXED", "Яка дробова частина?") == "1/2"
    assert to_format("393/25", "AVG", "...") == "15.72"
    assert to_format("1/3", "AVG", "...") == "1/3"
    assert to_format("10/2", "F-MIXED", "...") == "5"


def test_to_format_matches_all_train():
    # The answer value in any form -> exactly the train string.
    train, _, _ = load()
    for r in train.itertuples():
        f = Fraction(r.answer)
        alt = f"{f.numerator * 2}/{f.denominator * 2}"  # unreduced fraction instead of decimal/reduced
        assert to_format(normalize(alt), r.skill, r.statement) == r.answer, (r.id, alt, r.answer)


def test_code_timeout_and_output():
    assert run("print(2+3)")["out"].strip() == "5"
    assert run("while True: pass", timeout=2)["error"] == "timeout"
    assert not run("raise ValueError")["ok"]
    assert "network" in run("import socket; socket.create_connection(('1.1.1.1', 80))")["error"]


def test_teacher_grade_and_select():
    import pandas as pd
    from types import SimpleNamespace
    from teacher import grade, select
    t = SimpleNamespace(skill="AVG", statement="...", answer="0.5")
    # right value in another form: kept, answer line rewritten to the competition format
    assert grade("1/2 = 0,5\n**Відповідь:** 1/2", t) == ("0.5", "1/2 = 0,5\nВідповідь: 0.5")
    assert grade("Відповідь: 3", t) == ("3", None)
    assert grade("отже 0.5", t)[1] is None  # no answer line
    rows = pd.DataFrame({"id": ["a"] * 4 + ["b"], "hinted": [True, False, False, False, False],
                         "sample": [0, 0, 1, 2, 0], "correct": [True, True, True, True, False],
                         "solution": ["h", "xx", "xx", "y", None]})
    assert list(select(rows).solution) == ["y", "xx"]  # distinct, plain prompt first, shortest first, at most 2


def test_sft_holdout_and_format():
    from train_sft import holdout, to_prompt_completion
    ids = ["a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    h = holdout(ids, 0.2)
    assert len(h) == 2 and h <= set(ids) and h == holdout(ids, 0.2)  # by task, deterministic
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert to_prompt_completion({"messages": msgs}) == {"prompt": msgs[:1], "completion": msgs[1:]}


def test_split_disjoint(tmp_path):
    train, _, _ = load()
    s = split(train, path=str(tmp_path / "s.json"))
    v, d, p = map(set, (s["val"], s["dev"], s["pool"]))
    assert not (v & d or v & p or d & p)
    assert v | d | p == set(train.id)


def test_submit_vote():
    from submit_sft_tool import vote
    assert vote("5", "6", "6") == "6"  # majority
    assert vote("5", "6", "7") == "5" and vote(None, "6", "7") == "6"  # tie: earlier file, missing skipped
    assert vote(None, None) == "0"  # the row must still have a value


def test_tool_hints():
    from types import SimpleNamespace
    from prompts import tool, tool_hints
    t = SimpleNamespace(statement="Знайди неповну частку від ділення 260 на 12.", skill="N-DIVREM")
    assert tool_hints(t)[0]["content"].startswith(tool(t)[0]["content"]) and "a // b" in tool_hints(t)[0]["content"]
    assert tool_hints(SimpleNamespace(statement="2 + 2", skill="AVG")) == tool(SimpleNamespace(statement="2 + 2"))


def test_synth_answers():
    from decimal import ROUND_HALF_UP, Decimal

    from synth import PLACES, make
    df = make(300, seed=1, exclude={"Округли число 592 до сотень."})
    assert len(df) == 600 and df.statement.is_unique and df.id.is_unique
    for r in df.itertuples():
        if r.skill == "N-ROUND":
            n = int(r.statement.split()[2])
            p = next(k for k, w in PLACES.items() if w in r.statement)
            exp = (Decimal(n) / p).quantize(Decimal(1), ROUND_HALF_UP) * p
        else:
            a, b = map(int, re.findall(r"\d+", r.statement))
            exp = next(m for m in range(max(a, b), a * b + 1) if m % a == 0 and m % b == 0)
        assert Fraction(r.answer) == Fraction(exp), r
        assert r.answer == to_format(normalize(r.answer), r.skill, r.statement)
