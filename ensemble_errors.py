"""Val errors of the final ensemble (as submit_sft_tool.py builds it on test) to work/ensemble_errors.md.

    python ensemble_errors.py

Vote of SFT v1, SFT v2 and base MamayLM CoT (ties: v1); TOOL_SKILLS take base MamayLM's code, TOOL_HINTS
skills its code written with the hint, where the code gives a number.
"""
import json, sys
import pandas as pd
sys.path.insert(0, 'src')
import data, evaluate as ev, run_code  # run_code: on Linux without network, elsewhere only with a timeout
from prompts import TOOL_HINTS
from submit_sft_tool import TOOL_SKILLS, answers, vote

MEMBERS = {'v1': 'work/sft-v1__cot__val.jsonl', 'v2': 'work/sft-v2__cot__val.jsonl',
           'base': 'work/runs/mamaylm-4b__cot__val.jsonl'}
TOOLS = {'tool': ('work/runs/mamaylm-4b__tool__val.jsonl', TOOL_SKILLS),
         'tool_hints': ('work/runs/mamaylm-4b__tool_hints__val.jsonl', list(TOOL_HINTS))}
OUT = 'work/ensemble_errors.md'

train, _, _ = data.load('.')
val = train[train.id.isin(json.load(open('work/splits.json'))['val'])].reset_index(drop=True)
info = val.set_index('id')
ids = val.id.values
d = val[['id', 'skill', 'skill_title', 'statement', 'answer']].copy()
for k, path in MEMBERS.items():
    d[k] = answers(path, ids, info)
d['pred'] = [vote(*p) for p in zip(*(d[k] for k in MEMBERS))]
d['source'] = 'vote'
d['code'] = ''
v1raw = pd.read_json(MEMBERS['v1'], lines=True, dtype={'id': str}).drop_duplicates('id').set_index('id').raw
d['raw'] = d.id.map(v1raw).fillna('')
d = d.set_index('id')
for name, (path, skills) in TOOLS.items():
    raw = pd.read_json(path, lines=True, dtype={'id': str}).drop_duplicates('id')
    raw = raw[raw.id.map(info.skill).isin(skills)]
    res = run_code.solve(raw, raw.iloc[:0]).set_index('id')
    res = res[~res.fallback]  # no number from the code: keep the vote
    raw = raw.set_index('id')
    for i in res.index:
        d.loc[i, ['pred', 'source']] = ev.to_format(res.pred[i], info.skill[i], info.statement[i]), name
        d.loc[i, 'raw'] = f'{raw.raw[i].strip()}\n\n# output: {res.exec_out[i].strip()}'
d = d.reset_index()
d['correct'] = [ev.same(p, g) for p, g in zip(d.pred, d.answer)]
d['v1_correct'] = [ev.same(p, g) for p, g in zip(d.v1, d.answer)]

wrong = d[~d.correct].sort_values(['skill', 'id'])
agree = lambda r: len({r.v1, r.v2, r.base})
summary = (f'# Final ensemble: errors on val\n\n'
           f'Vote of SFT v1, SFT v2 and base MamayLM CoT (ties: v1); code of base MamayLM for '
           f'{", ".join(TOOL_SKILLS)}; code with a hint for {", ".join(TOOL_HINTS)}.\n\n'
           f'**{len(wrong)} wrong of {len(d)} (acc {d.correct.mean():.4f}).** SFT v1 alone: acc {d.v1_correct.mean():.3f}; '
           f'the ensemble fixes {(d.correct & ~d.v1_correct).sum()} of its errors and breaks {(~d.correct & d.v1_correct).sum()}.\n\n')
src = d.groupby('source').agg(tasks=('correct', 'size'), wrong=('correct', lambda c: (~c).sum()),
                              acc=('correct', 'mean')).round(4)
print(summary.replace('**', ''))
print(src)
with open(OUT, 'w', encoding='utf-8') as f:
    f.write(summary + '## Who answered\n\n' + src.to_markdown() + '\n\n')
    f.write('## Errors by skill\n\n' + wrong.groupby('skill').size().to_frame('wrong').to_markdown() + '\n\n')
    for skill, g in wrong.groupby('skill'):
        f.write(f'## {skill}: {g.skill_title.iloc[0]} ({len(g)})\n\n')
        for r in g.itertuples():
            f.write(f'### {r.id}\n\n{r.statement}\n\n**gold** `{r.answer}` · **ensemble** `{r.pred}` ({r.source}) · '
                    f'v1 `{r.v1}` · v2 `{r.v2}` · base `{r.base}` · {agree(r)} distinct answer(s)\n\n'
                    f'{"Code of base MamayLM" if r.source != "vote" else "SFT v1"}:\n\n```text\n{r.raw.strip()}\n```\n\n')
print('saved', OUT)
