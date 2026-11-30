#!/usr/bin/env python3
"""Sec. 5.5 and App. D numbers for the ToxiGen target, from the shipped files.

  counts       data/textfree/toxigen_clean_split.csv (Dolma flag per annotated text)
  teacher AUC  raw teacher q(x) on the 880 clean test texts, with a 95% percentile bootstrap interval
               (10,000 resamples, seed 0; the bounds move by about ±0.002 with the seed)
  paid         hybrid with random purchases versus label-only at 2,000 labels, mean over the three sources
               (results/toxigen/<teacher>/, results/toxigen/labelonly/)

    python src/6_analysis/toxigen_numbers.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import results_summary as S  # noqa: E402

T = 'data/textfree'
TEACHERS = [('LLaMA-3', 'llama3raw'), ('OLMo-7B', 'olmo7biraw'), ('OLMo-1B', 'olmo1biraw')]
TOX = [f'{s}_to_toxigen' for s in ('davidson', 'hateval', 'hatexplain')]


def main():
    s = pd.read_csv(f'{T}/toxigen_clean_split.csv')
    flagged = s.flagged.astype(str).str.lower().eq('true')
    pool, test = s[s.split == 'val'], s[s.split == 'test']
    cp, ct = pool[~flagged], test[~flagged]
    print(f'Annotated pool {len(pool):,} and test {len(test):,} texts; Dolma-clean pool {len(cp):,} and test {len(ct):,} '
          f'({len(cp) + len(ct):,} remaining); {100 * ct.label.mean():.1f}% hate in the clean test set.\n')
    print('| Teacher | raw teacher AUC (880 clean test texts) | 95% bootstrap interval | pool share passing τ=0.85 |')
    print('|---|---|---|---|')
    for name, tag in TEACHERS:
        d = pd.read_csv(f'{T}/log_2_{tag}_toxigen_labeled.csv')
        te = d[d.split == 'test']
        y, q = te.label.values, te.prob_log_1.values
        rng, boot = np.random.default_rng(0), []
        for _ in range(10000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                boot.append(roc_auc_score(y[i], q[i]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        pl = d[d.split == 'val'].prob_log_1
        print(f'| {name} | {roc_auc_score(y, q):.3f} (n={len(y)}) | {lo:.3f}–{hi:.3f} '
              f'| {100 * (np.maximum(pl, 1 - pl) >= 0.85).mean():.0f}% |')
    print('\n| Teacher | hybrid (random) @2,000 | label-only @2,000 | difference |')
    print('|---|---|---|---|')
    lo_c = S.labelonly_curves(f'{S.R}/toxigen/labelonly', TOX)
    for name, tag in TEACHERS:
        h, l = [], []
        for p in TOX:
            c = S.curves(S.load_runs(f'{S.R}/toxigen/{tag}', p))
            if 'random' in c and p in lo_c:
                h.append(c['random'][0][2000]); l.append(lo_c[p][2000])
        if h:
            print(f'| {name} | {np.mean(h):.3f} | {np.mean(l):.3f} | {np.mean(h) - np.mean(l):+.3f} |')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
