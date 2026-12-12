"""Heatmap of val accuracy per skill: base MamayLM CoT and every SFT version -> work/heatmap_sft.png.

    python heatmap_sft.py
"""
import json, sys
import matplotlib.pyplot as plt, pandas as pd, seaborn as sns
sys.path.insert(0, 'src')
import data, evaluate as ev

RUNS = {'base cot': 'work/runs/mamaylm-4b__cot__val.jsonl',
        **{f'sft-v{k}': f'work/sft-v{k}__cot__val.jsonl' for k in range(1, 5)}}

train, _, _ = data.load('.')
val = train[train.id.isin(json.load(open('work/splits.json'))['val'])]
info = val.set_index('id')


def run(path):
    d = pd.read_json(path, lines=True, dtype={'id': str}).drop_duplicates('id')
    d['pred'] = [ev.to_format(ev.parse(r)[0], info.skill[i], info.statement[i]) for i, r in zip(d.id, d.raw)]
    return ev.score(d, val)


scored = {name: run(p) for name, p in RUNS.items()}
heat = pd.DataFrame({name: ev.by(d, 'skill')['mean'] for name, d in scored.items()})
heat.loc['ALL'] = [d.correct.mean() for d in scored.values()]
heat = pd.concat([heat.drop('ALL').sort_values('sft-v1'), heat.loc[['ALL']]])

plt.figure(figsize=(7, 11))
sns.heatmap(heat, annot=True, fmt='.2f', cmap='RdYlGn', vmin=0.5, vmax=1)
plt.title('Val accuracy per skill: base vs SFT'); plt.tight_layout()
plt.savefig('work/heatmap_sft.png', dpi=120)
print(heat.loc['ALL'].round(3).to_dict())
