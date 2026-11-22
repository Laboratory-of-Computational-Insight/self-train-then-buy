#!/usr/bin/env python3
"""D2 (camera_ready/10_METHODOLOGY.md, search E4a-3): does memorisation inflate the teacher's free labels?

For each benchmark POOL (the texts the teacher pseudo-labels in the zero-label and hybrid policies) and each teacher,
compare Dolma-flagged with clean pool texts (flag = exact match or any 13-word window in Dolma 1.7, as in
src/5_contamination/dolma_overlap.py):
  pass      share of texts whose raw teacher score is confident (max(q, 1-q) >= tau = .85), i.e. get a pseudo-label
  acc       accuracy of those pseudo-labels against gold (gold is used post hoc only)
  acc_hate / acc_nonhate   the same within each gold class, which removes the class-mix difference between groups
  auc       raw teacher ROC-AUC on all pool texts of the group
Differences are flagged minus clean, with 95 % percentile bootstrap intervals (1,000 draws, seed 0, texts resampled
within each group). Descriptive only: flagged and clean texts also differ in type, so this cannot prove or rule out
memorisation. Dolma is OLMo's pretraining corpus; for LLaMA-3 the flag only marks "public on the web".

  python3 src/5_contamination/dolma_pool_pseudolabels.py
Output: printed table + data/full/contamination/dolma/pool_pseudolabels_flagged_vs_clean.csv
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

D = 'data/full'; O = 'data/full/contamination/dolma'
TAU = 0.85
TEACHERS = {'LLaMA-3': 'llama3raw', 'OLMo-7B-Instruct': 'olmo7biraw', 'OLMo-1B-Instruct': 'olmo1biraw'}


def pool(ds, tag):
    """-> texts, gold labels, raw teacher score on the adaptation pool (split 'val')."""
    if ds == 'hateval':
        d = pd.read_csv(f'{D}/hateval_{tag}_run_run_val.csv'); return d.data.astype(str), d.label.values, d.llama_prob_1.values
    d = pd.read_csv(f'{D}/log_2_{tag}_{ds}_labeled.csv'); d = d[d.split == 'val']
    return d.data.astype(str), d.label.values, d.prob_log_1.values


def stats(y, q):
    conf = np.maximum(q, 1 - q) >= TAU; pred = (q >= 0.5).astype(int); ok = pred == y
    out = {'n': len(y), 'hate': y.mean(), 'pass': conf.mean(), 'acc': ok[conf].mean() if conf.any() else np.nan}
    for name, c in (('acc_hate', 1), ('acc_nonhate', 0)):
        m = conf & (y == c); out[name] = ok[m].mean() if m.any() else np.nan
    out['auc'] = roc_auc_score(y, q) if len(set(y)) == 2 else np.nan
    return out


def boot(y, q, fl, rng, n=1000):
    ic, iflag = np.where(~fl)[0], np.where(fl)[0]; keys = ('pass', 'acc', 'acc_hate', 'acc_nonhate', 'auc'); out = {k: [] for k in keys}
    for _ in range(n):
        c, g = rng.choice(ic, len(ic)), rng.choice(iflag, len(iflag))
        sc, sg = stats(y[c], q[c]), stats(y[g], q[g])
        for k in keys:
            out[k].append(sg[k] - sc[k])
    return {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in out.items()}


def main():
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    rows = []
    for ds in ['davidson', 'hateval', 'hatexplain']:
        f = pd.read_csv(f'{O}/{ds}_pool.csv'); fmap = dict(zip(f.data.astype(str), (f.exact > 0) | f.frag13.astype(bool)))
        for name, tag in TEACHERS.items():
            t, y, q = pool(ds, tag); fl = t.map(fmap)
            if fl.isna().any():
                raise ValueError(f'{ds}/{tag}: {int(fl.isna().sum())} pool texts have no Dolma result')
            fl = fl.values.astype(bool); sc, sg = stats(y[~fl], q[~fl]), stats(y[fl], q[fl])
            ci = boot(y, q, fl, np.random.default_rng(0))
            row = dict(pool=ds, teacher=name, n_clean=sc['n'], n_flagged=sg['n'], hate_clean=sc['hate'], hate_flagged=sg['hate'])
            for k in ('pass', 'acc', 'acc_hate', 'acc_nonhate', 'auc'):
                row.update({f'{k}_clean': sc[k], f'{k}_flagged': sg[k], f'{k}_diff': sg[k] - sc[k],
                            f'{k}_ci_lo': ci[k][0], f'{k}_ci_hi': ci[k][1]})
            rows.append(row)
            print(f'{ds:10s} {name:17s} n {sc["n"]}/{sg["n"]} hate {sc["hate"]:.0%}/{sg["hate"]:.0%} | '
                  + ' | '.join(f'{k} {sc[k]:.3f}/{sg[k]:.3f} ({sg[k]-sc[k]:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}])'
                               for k in ('pass', 'acc', 'acc_hate', 'acc_nonhate', 'auc')), flush=True)
    pd.DataFrame(rows).to_csv(f'{O}/pool_pseudolabels_flagged_vs_clean.csv', index=False)
    print(f'(clean/flagged) wrote {O}/pool_pseudolabels_flagged_vs_clean.csv')


if __name__ == '__main__':
    main()
