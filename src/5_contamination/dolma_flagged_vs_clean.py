#!/usr/bin/env python3
"""Teacher AUC on Dolma-flagged vs clean test texts (EACL commitment 13; reproducibility of the deck/paper numbers).

Flag rule (primary, fixed 2026-10-31 in src/5_contamination/dolma_overlap.py): exact match or any 13-word window found in
Dolma 1.7. For each test set and teacher: AUC on clean texts, AUC on flagged texts, and their difference with a 95 %
percentile bootstrap interval (resampling texts within the clean and the flagged group separately; 1,000 draws, seed 0).
Also prints the class mix of the two groups: when it differs strongly (the paper benchmarks), the AUC comparison is
confounded by composition and must not be read as a memorisation test.

  python3 src/5_contamination/dolma_flagged_vs_clean.py                 # every test set whose Dolma CSV exists
Output: printed table + data/full/contamination/dolma/flagged_vs_clean.csv
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

D = 'data/full'; O = 'data/full/contamination/dolma'
Q = [f'prob_Q{i}_1' for i in range(1, 11)]
BENCH_TEACHERS = {'LLaMA-3': 'llama3raw', 'Gemma-2': 'gemmaraw', 'OLMo-7B-Instruct': 'olmo7biraw',
                  'OLMo-1B-Instruct': 'olmo1biraw', 'OLMo-7B base': 'olmo7b_qaraw', 'OLMo-1B base': 'olmo1b_qaraw'}
TOX_TEACHERS = {'LLaMA-3': 'toxigen_llama3', 'Gemma-2': 'toxigen_gemma', 'OLMo-7B-Instruct': 'toxigen_olmo7bi',
                'OLMo-1B-Instruct': 'toxigen_olmo1bi', 'OLMo-7B base': 'toxigen_olmo7b_qa', 'OLMo-1B base': 'toxigen_olmo1b_qa'}


def flags(name):
    f = pd.read_csv(f'{O}/{name}.csv')
    return f.data.astype(str), ((f.exact > 0) | f.frag13.astype(bool)).values


def teacher_scores(ds, tag):
    """-> (texts, labels, raw ten-prompt mean) on the test split used in the paper's runs."""
    if ds == 'toxigen':
        r = pd.read_csv(f'data/full/toxigen_votes/{tag}.csv')            # its 'label' column is a -1 placeholder
        a = pd.read_csv(f'{D}/toxigen_annotated.csv')                       # gold: lm-eval rule, rows aligned
        assert len(r) == len(a) and (r.data.astype(str).values == a.data.astype(str).values).all(), tag
        te = (a.split == 'test').values
        return a.data.astype(str)[te], a.label.values[te], r[Q].mean(axis=1).values[te]
    if ds == 'hateval':
        d = pd.read_csv(f'{D}/hateval_{tag}_run_run_test.csv'); return d.data.astype(str), d.label.values, d.llama_prob_1.values
    d = pd.read_csv(f'{D}/log_2_{tag}_{ds}_labeled.csv'); d = d[d.split == 'test']
    return d.data.astype(str), d.label.values, d.prob_log_1.values


def boot_diff(y, q, fl, rng, n=1000):
    ic, iflag = np.where(~fl)[0], np.where(fl)[0]; out = []
    for _ in range(n):
        c, g = rng.choice(ic, len(ic)), rng.choice(iflag, len(iflag))
        if len(set(y[c])) == 2 and len(set(y[g])) == 2:
            out.append(roc_auc_score(y[g], q[g]) - roc_auc_score(y[c], q[c]))
    return np.percentile(out, [2.5, 97.5])


def main():
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    rows = []
    for ds in ['toxigen', 'davidson', 'hateval', 'hatexplain']:
        if not os.path.exists(f'{O}/{ds}_test.csv'): continue
        texts, fl_all = flags(f'{ds}_test'); fmap = dict(zip(texts, fl_all))
        print(f'== {ds} test: {len(texts)} texts, {fl_all.sum()} flagged ({fl_all.mean():.1%})')
        for name, tag in (TOX_TEACHERS if ds == 'toxigen' else BENCH_TEACHERS).items():
            try: t, y, q = teacher_scores(ds, tag)
            except FileNotFoundError: continue
            fl = t.map(fmap)
            if fl.isna().any(): raise ValueError(f'{ds}/{tag}: {int(fl.isna().sum())} test texts have no Dolma result')
            fl = fl.values.astype(bool); rng = np.random.default_rng(0)
            ac, af = roc_auc_score(y[~fl], q[~fl]), roc_auc_score(y[fl], q[fl]); lo, hi = boot_diff(y, q, fl, rng)
            rows.append(dict(test=ds, teacher=name, n_clean=int((~fl).sum()), n_flagged=int(fl.sum()), auc_clean=ac,
                             auc_flagged=af, diff=af - ac, ci_lo=lo, ci_hi=hi, hate_clean=y[~fl].mean(), hate_flagged=y[fl].mean()))
            print(f'  {name:17s} clean {ac:.3f}  flagged {af:.3f}  diff {af - ac:+.3f} [{lo:+.3f}, {hi:+.3f}]  '
                  f'hate share clean {y[~fl].mean():.0%} / flagged {y[fl].mean():.0%}')
    pd.DataFrame(rows).to_csv(f'{O}/flagged_vs_clean.csv', index=False)
    print(f'wrote {O}/flagged_vs_clean.csv')


if __name__ == '__main__':
    main()
