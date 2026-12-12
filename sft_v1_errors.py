"""Val errors of the SFT model: summary to the console, every wrong example to work/sft_<version>_errors.md.

    python sft_v1_errors.py [v1|v2|...] [tool]

With tool, TOOL_SKILLS take the answer of base MamayLM's code (as in the submission), where the code gives a number.
"""
import json, os, sys
from fractions import Fraction
import pandas as pd
sys.path.insert(0, 'src')
import data, evaluate as ev

V = sys.argv[1] if len(sys.argv) > 1 else 'v1'
TOOL = 'tool' in sys.argv[2:]
NAME = V + ('_tools' if TOOL else '')
SFT, BASE, OUT = f'work/sft-{V}__cot__val.jsonl', 'work/runs/mamaylm-4b__cot__val.jsonl', f'work/sft_{NAME}_errors.md'
TOOL_RUN = 'work/runs/mamaylm-4b__tool__val.jsonl'
from submit_sft_tool import TOOL_SKILLS

train, _, _ = data.load('.')
val = train[train.id.isin(json.load(open('work/splits.json'))['val'])]
info = val.set_index('id')

def run(path):
    d = pd.read_json(path, lines=True, dtype={'id': str}).drop_duplicates('id')
    d['pred'] = [ev.to_format(ev.parse(r)[0], info.skill[i], info.statement[i]) for i, r in zip(d.id, d.raw)]
    return ev.score(d, val)

def kind(r):
    if r.pred is None:
        return 'no number' if r.finish_reason != 'length' else 'truncated'
    if Fraction(r.pred) == Fraction(r.answer):
        return 'right value, wrong form'  # 0.5 instead of 1/2
    for e in json.loads(info.typical_errors[r.id] or '[]'):
        v = ev.normalize(e['value'])
        if v is not None and Fraction(v) == Fraction(r.pred):
            return f"typical: {e['id']}"
    return 'other (arithmetic / logic)'

sft = run(SFT)
if TOOL:
    import run_code  # runs the model's code: on Linux without network, elsewhere only with a timeout
    raw = pd.read_json(TOOL_RUN, lines=True, dtype={'id': str}).drop_duplicates('id')
    raw = raw[raw.id.map(info.skill).isin(TOOL_SKILLS)].set_index('id')
    res = run_code.solve(raw.reset_index(), raw.iloc[:0].reset_index()).set_index('id')
    res = res[~res.fallback]  # no number from the code: keep the SFT answer
    i = sft.id.isin(res.index)
    ids = sft.id[i]
    sft.loc[i, 'pred'] = [ev.to_format(res.pred[k], info.skill[k], info.statement[k]) for k in ids]
    sft.loc[i, 'raw'] = [f'{raw.raw[k].strip()}\n\n# output: {res.exec_out[k].strip()}' for k in ids]
    sft.loc[i, 'finish_reason'] = raw.finish_reason[ids].values
    sft['correct'] = [ev.same(p, g) for p, g in zip(sft.pred, sft.answer)]
# base run is optional: without it there is no "broken by SFT" comparison
base = run(BASE) if os.path.exists(BASE) else None
if base is not None:
    sft = sft.merge(base[['id', 'pred', 'correct']].rename(columns={'pred': 'base_pred', 'correct': 'base_correct'}),
                    on='id', how='left')

wrong = sft[~sft.correct].merge(val[['id', 'statement', 'skill_title']], on='id').sort_values(['skill', 'id'])
wrong['kind'] = wrong.apply(kind, axis=1)

by = sft.groupby('skill').correct.agg(acc='mean', n='size')
if base is not None:
    by['base'] = sft.groupby('skill').base_correct.mean()
print(f'SFT val acc {sft.correct.mean():.3f}, wrong {len(wrong)} of {len(sft)}')
print(by.sort_values('acc').head(10).round(2))
print(wrong.kind.value_counts().to_string())

with open(OUT, 'w', encoding='utf-8') as f:
    f.write(f'# SFT {V}{" + tool for " + ", ".join(TOOL_SKILLS) if TOOL else ""}: errors on val\n\n{len(wrong)} wrong of {len(sft)} (acc {sft.correct.mean():.3f}).\n\n')
    f.write('## Error types\n\n' + wrong.kind.value_counts().to_frame('n').to_markdown() + '\n\n')
    f.write('## Errors by skill\n\n' + pd.crosstab(wrong.skill, wrong.kind).to_markdown() + '\n\n')
    for skill, g in wrong.groupby('skill'):
        f.write(f'## {skill}: {g.skill_title.iloc[0]} ({len(g)} errors)\n\n')
        for r in g.itertuples():
            line = f'**gold** `{r.answer}` · **SFT** `{r.pred}` · {r.kind}'
            if base is not None:
                line += f" · **base** `{r.base_pred}` ({'right' if r.base_correct else 'wrong'})"
            f.write(f'### {r.id}\n\n{r.statement}\n\n{line}\n\n```text\n{r.raw.strip()}\n```\n\n')
print('saved', OUT)
