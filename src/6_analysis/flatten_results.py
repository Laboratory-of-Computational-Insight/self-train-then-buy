#!/usr/bin/env python3
"""Dump the FULL raw free-recovery results (every pair × seed × arm × round/budget) to the folder:
  - full_pure_st.csv   : every self-training round (pure ST / distillation)
  - full_hybrid.csv    : every hybrid phase-2 budget point
  - FULL_RESULTS.md    : human-readable per-pair tables (all arms, all budgets, mean±std over seeds)
Re-run any time to refresh.  TBD / (n#) mark unfinished cells.
"""
import os, re, json, glob
from datetime import datetime
import numpy as np, pandas as pd

OUT = 'results/zero_label_and_hybrid/llama3raw'
FOLDER = 'results/flat'
PAIRS = ['davidson_to_hateval', 'hateval_to_davidson', 'davidson_to_hatexplain',
         'hateval_to_hatexplain', 'hatexplain_to_davidson', 'hatexplain_to_hateval']
PURE = ['jsd_agree', 'bert_conf', 'random', 'llama_conf']
BUDS = list(range(200, 2001, 200))


def load():
    S = {}
    for f in glob.glob(os.path.join(OUT, '*_s*.json')):
        m = re.match(r'(.+)_s(\d+)\.json$', os.path.basename(f))
        S.setdefault(m.group(1), {})[int(m.group(2))] = json.load(open(f))
    return S


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return None, None, 0
    return float(np.mean(xs)), float(np.std(xs)), len(xs)


def cell(xs):
    m, s, n = ms(xs)
    if n == 0: return "TBD"
    return f"{m:.3f}±{s:.3f}" + ("" if n == 3 else f"·n{n}")


S = load()

# ---------- CSV 1: pure ST (every round) ----------
rows = []
for p in PAIRS:
    for s, j in S.get(p, {}).items():
        for arm, v in j.get('pure_st', {}).items():
            for r in v.get('traj', []):
                if 'auc' in r:
                    rows.append(dict(pair=p, seed=s, arm=arm, round=r.get('round'),
                                     auc=r['auc'], n_sel=r.get('n_sel'), pseudo_acc=r.get('pseudo_acc')))
pd.DataFrame(rows).to_csv(f'{FOLDER}/full_pure_st.csv', index=False)

# ---------- CSV 2: hybrid (every budget) ----------
rows = []
for p in PAIRS:
    for s, j in S.get(p, {}).items():
        for arm, v in j.get('hybrid', {}).items():
            for r in v.get('phase2', []):
                if 'auc' in r:
                    rows.append(dict(pair=p, seed=s, st_arm=v.get('st'), al_arm=v.get('al'),
                                     n_gold=r.get('n_gold'), auc=r['auc'], minrec=r.get('minrec'),
                                     n_train=r.get('n_train'), n_min_pick=r.get('n_min_pick'),
                                     n_maj_pick=r.get('n_maj_pick')))
pd.DataFrame(rows).to_csv(f'{FOLDER}/full_hybrid.csv', index=False)

# ---------- Markdown: per-pair full tables ----------
L = []; W = L.append
W(f"# Full raw results — free-recovery (llama3raw)\n_generated {datetime.now():%Y-%m-%d %H:%M} · mean±std over seeds; `·n#` = fewer than 3 seeds; TBD = none yet_\n")
W("Machine-readable: `full_pure_st.csv` (every ST round), `full_hybrid.csv` (every hybrid budget). Per-seed JSON in `llama3raw/`.\n")
for p in PAIRS:
    sd = S.get(p, {})
    seeds = sorted(sd)
    W(f"\n## {p.replace('_to_',' → ')}  (seeds: {seeds or 'none'})\n")
    # pure ST curves
    rounds = sorted({r.get('round') for s in sd for a in PURE if a in sd[s].get('pure_st', {})
                     for r in sd[s]['pure_st'][a].get('traj', []) if 'auc' in r})
    W("**Pure self-training — AUC by round**\n")
    W("| arm | " + " | ".join(f"r{r}" for r in rounds) + " |" if rounds else "| arm | (TBD) |")
    W("|" + "---|" * (len(rounds) + 1))
    for a in PURE:
        cells = []
        for rd in rounds:
            xs = []
            for s in sd:
                tr = sd[s].get('pure_st', {}).get(a, {}).get('traj', [])
                xs.append(next((r['auc'] for r in tr if r.get('round') == rd and 'auc' in r), None))
            cells.append(cell(xs))
        W(f"| {a} | " + " | ".join(cells) + " |")
    # hybrid curves
    arms = sorted({a for s in sd for a in sd[s].get('hybrid', {})})
    W("\n**Hybrid — AUC by gold budget** (+ minority recall @2000)\n")
    W("| st·al arm | " + " | ".join(str(b) for b in BUDS) + " | minrec@2k |")
    W("|" + "---|" * (len(BUDS) + 2))
    for a in arms:
        cells = []
        for b in BUDS:
            xs = [next((r['auc'] for r in sd[s].get('hybrid', {}).get(a, {}).get('phase2', [])
                        if r.get('n_gold') == b and 'auc' in r), None) for s in sd]
            cells.append(cell(xs))
        mr = [next((r['minrec'] for r in sd[s].get('hybrid', {}).get(a, {}).get('phase2', [])
                    if r.get('n_gold') == 2000 and 'minrec' in r), None) for s in sd]
        W(f"| {a.replace('__','·')} | " + " | ".join(cells) + f" | {cell(mr)} |")
    if not arms:
        W("| (TBD) |")
open(f'{FOLDER}/FULL_RESULTS.md', 'w').write("\n".join(L) + "\n")

np_pure = len(pd.read_csv(f'{FOLDER}/full_pure_st.csv')) if os.path.exists(f'{FOLDER}/full_pure_st.csv') else 0
np_hyb = len(pd.read_csv(f'{FOLDER}/full_hybrid.csv')) if os.path.exists(f'{FOLDER}/full_hybrid.csv') else 0
print(f"wrote full_pure_st.csv ({np_pure} rows), full_hybrid.csv ({np_hyb} rows), FULL_RESULTS.md")
