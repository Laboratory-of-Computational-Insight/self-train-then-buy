#!/usr/bin/env python3
"""App. A precision check: LLaMA-3 relabelled with a float32 output layer versus the original bfloat16 scores.

  original : data/textfree/log_2_llama3_<ds>_labeled.csv, data/textfree/toxigen_votes/toxigen_llama3.csv
  float32  : data/textfree/llama3_fp32_check/<ds>_llama3.csv   (src/2_teachers/llama3_label.py --fp32-head)

q(x) = mean of the ten prompt probabilities. Pools and test sets are those the runs use (HatEval: the 5,000 / 2,000
re-split; ToxiGen: the Dolma-clean 8,012 / 880). Rows are matched by text (SHA-1), so no text is needed.

    python src/6_analysis/fp32_check.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

T = 'data/textfree'
V = [f'prob_Q{i}_1' for i in range(1, 11)]
K = 'data__sha1'


def q(df, suf=''):
    return df[[v + suf for v in V]].astype(float).clip(1e-6, 1 - 1e-6).mean(axis=1)


def main():
    clean = pd.read_csv(f'{T}/toxigen_clean_split.csv')
    clean = clean[~clean.flagged.astype(str).str.lower().eq('true')]
    print('| Target | max \\|Δq(x)\\| | pool passing τ=0.85 (bf16 → fp32) | test AUC (bf16 → fp32) |')
    print('|---|---|---|---|')
    worst = 0.0
    for ds in ('davidson', 'hateval', 'hatexplain', 'toxigen'):
        std = pd.read_csv(f'{T}/toxigen_votes/toxigen_llama3.csv' if ds == 'toxigen' else f'{T}/log_2_llama3_{ds}_labeled.csv')
        f32 = pd.read_csv(f'{T}/llama3_fp32_check/{ds}_llama3.csv')
        m = std[[K] + V].drop_duplicates(K).merge(f32[[K] + V].drop_duplicates(K), on=K, suffixes=('', '_32'))
        m['q'], m['q32'] = q(m), q(m, '_32')
        worst = max(worst, float((m.q - m.q32).abs().max()))
        if ds == 'hateval':
            pool = pd.read_csv(f'{T}/hateval_llama3raw_run_run_val.csv')
            test = pd.read_csv(f'{T}/hateval_llama3raw_run_run_test.csv')
        elif ds == 'toxigen':
            pool, test = clean[clean.split == 'val'], clean[clean.split == 'test']
        else:
            s = pd.read_csv(f'{T}/log_2_llama3raw_{ds}_labeled.csv')
            pool, test = s[s.split == 'val'], s[s.split == 'test']
        P = pool[[K]].merge(m, on=K)
        Te = test[[K, 'label']].merge(m, on=K)
        n = lambda x: int((np.maximum(x, 1 - x) >= 0.85).sum())
        print(f'| {ds} | {(m.q - m.q32).abs().max():.4f} | {n(P.q):,} → {n(P.q32):,} '
              f'| {roc_auc_score(Te.label, Te.q):.5f} → {roc_auc_score(Te.label, Te.q32):.5f} |')
    print(f'\nLargest change of q(x) over all four datasets: {worst:.4f}')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
