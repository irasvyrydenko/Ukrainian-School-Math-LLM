"""Bar chart of overall val accuracy of every approach -> work/accuracy_overview.png.

    python plot_overview.py
"""
import matplotlib.pyplot as plt
import pandas as pd

per_skill = pd.read_csv('work/accuracy_per_skill.csv')
cols = per_skill.columns[3:]
prompting = per_skill[cols].mul(per_skill.n, axis=0).sum() / per_skill.n.sum()  # weighted by tasks per skill

# shortcut: SFT and ensemble numbers copied from heatmap_sft.py and ensemble_errors.md; rerun those if runs change
acc = {**{c.replace('mamaylm-4b|', 'MamayLM ').replace('gemma-3-4b|', 'Gemma '): v for c, v in prompting.items()},
       'SFT v1': 0.963, 'SFT v2': 0.958, 'SFT v3': 0.936, 'SFT v4': 0.953, 'Final ensemble': 0.998}
color = ['#9aa5b1' if k.startswith('Gemma') else '#5b8def' if k.startswith('MamayLM') else
         '#f0a030' if k.startswith('SFT') else '#2e9e5b' for k in acc]

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(list(acc), list(acc.values()), color=color)
ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.5, 1.04)
ax.set_xlabel('Val accuracy (915 problems)')
ax.set_title('Overall val accuracy: prompting → fine-tuning → ensemble')
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('work/accuracy_overview.png', dpi=120)
