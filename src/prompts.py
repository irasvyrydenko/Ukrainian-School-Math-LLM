import json
import random

FORMAT = ("В останньому рядку напиши «Відповідь: <число>». Лише число: ціле, десятковий дріб "
          "через крапку або звичайний нескоротний дріб a/b, без одиниць виміру.")


def _user(text):
    return [{"role": "user", "content": text}]


def zero_shot(task, **_):
    return _user(f"{task.statement}\n\nНе пиши розв'язання. {FORMAT}")


def cot(task, **_):
    return _user(f"{task.statement}\n\nРозв'яжи задачу крок за кроком. {FORMAT}")


def plan_then_solve(task, **_):
    return _user(f"{task.statement}\n\nСпочатку визнач, що дано і що треба знайти, і склади план "
                 f"розв'язання. Потім виконай план крок за кроком, уважно рахуючи. {FORMAT}")


def tool(task, **_):
    return _user(f"{task.statement}\n\nНапиши програму на Python, яка обчислює відповідь і друкує "
                 "її через print() останнім рядком. Для дробів використовуй fractions.Fraction. "
                 "Дай код в одному блоці ```python ... ```.")


# Coding advice only, never the answer. Val: N-DIVREM 0.44 -> 1.00 (the model used / instead of //).
# Hints for GCD/LCM, rounding and decimals were tried and dropped: no better than CoT, N-GCD fell 1.00 -> 0.00.
TOOL_HINTS = {"N-DIVREM": "Неповна частка — це цілочислове ділення a // b, остача — a % b. Не використовуй /."}


def tool_hints(task, **_):
    msgs = tool(task)
    if task.skill in TOOL_HINTS:
        msgs[0]["content"] += " " + TOOL_HINTS[task.skill]
    return msgs


def _example_answer(ex):
    hints = json.loads(ex.hints) if ex.get("hints") else []
    steps = json.loads(ex.steps) if ex.get("steps") else []
    text = hints[1] if len(hints) > 1 else ""
    if steps:
        text += f" Проміжні результати: {', '.join(map(str, steps))}."
    return f"{text.strip()}\nВідповідь: {ex.answer}"


def pick_examples(task, pool, k=3):
    """k examples from pool only, same skill first. The choice is deterministic per task id."""
    rnd = random.Random(task.id)
    same = pool[(pool.skill == task.skill) & (pool.id != task.id)]
    other = pool[pool.skill != task.skill]
    idx = rnd.sample(list(same.index), min(k, len(same)))
    idx += rnd.sample(list(other.index), k - len(idx))
    return pool.loc[idx]


def few_shot(task, pool, k=3, **_):
    msgs = []
    for _, ex in pick_examples(task, pool, k).iterrows():
        msgs += cot(ex) + [{"role": "assistant", "content": _example_answer(ex)}]
    return msgs + cot(task)


STRATEGIES = {"zero_shot": zero_shot, "cot": cot, "few_shot": few_shot,
              "plan_then_solve": plan_then_solve, "tool": tool, "tool_hints": tool_hints}


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
