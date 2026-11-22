#!/usr/bin/env python3
"""
Generate the two appendix tables Dan asked for, straight from the run outputs:

  A. Prior-work adaptation baselines, per transfer, mean +- seed SD.
     (DAPT/TAPT, UDALM, tri-training, multi-source pooling)
  B. Seed standard deviations for every headline policy -- the free frontier
     (Table 3) and the hybrid budget curve (Table 5).

Nothing is hand-typed: every cell is recomputed from results/ and
results/flat/. Run it again after any rerun.

    python3 src/6_analysis/appendix_tables.py > /tmp/appendix.tex

Notes on provenance
  * tri-training reports the FINAL round (its `our_split`), not `round0_ensemble`.
  * multi-source pooling is leave-one-dataset-out: it trains on the other two
    corpora, so its value depends only on the TARGET. The same number therefore
    appears for both transfers into a given target, by construction.
  * baselines use `our_split` (the same target test split as every other table).
"""
import glob
import json
import statistics as st

import pandas as pd

PAIRS = [('davidson_to_hateval', r'Davidson $\rightarrow$ HatEval'),
         ('hateval_to_davidson', r'HatEval $\rightarrow$ Davidson'),
         ('davidson_to_hatexplain', r'Davidson $\rightarrow$ HateXplain'),
         ('hatexplain_to_davidson', r'HateXplain $\rightarrow$ Davidson'),
         ('hateval_to_hatexplain', r'HatEval $\rightarrow$ HateXplain'),
         ('hatexplain_to_hateval', r'HateXplain $\rightarrow$ HatEval')]
P = [p for p, _ in PAIRS]
RES = 'results/baselines'
UPD = 'results/flat'


def cell(vals, dec=3):
    """mean +- seed sd, formatted as .xxx{\\tiny +-.xxx}"""
    if not vals:
        return '---'
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f'.{round(m*10**dec):0{dec}d}\\,{{\\tiny$\\pm$.{round(s*10**dec):0{dec}d}}}'


# ---------- A. prior-work baselines ----------
def baseline_vals(fam, pair, key='our_split'):
    out = []
    for f in glob.glob(f'{RES}/{fam}/*{pair}_s4*.json'):
        d = json.load(open(f))
        if key in d and isinstance(d[key], dict) and 'auc' in d[key]:
            out.append(d[key]['auc'])
    return out


def pooled_vals(pair):
    """leave-one-dataset-out: keyed by TARGET only."""
    tgt = pair.split('_to_')[1]
    out = []
    for f in glob.glob(f'{RES}/multi_source_pooling/pooled_{tgt}_s4*.json'):
        d = json.load(open(f))
        out.append(d['pooled_full']['our_split']['auc'])
    return out


def table_a():
    fams = [('Multi-source pooling$^{\\ddagger}$', lambda p: pooled_vals(p)),
            ('DAPT/TAPT', lambda p: baseline_vals('dapt_tapt', p)),
            ('UDALM', lambda p: baseline_vals('udalm', p)),
            ('Tri-training', lambda p: baseline_vals('tri_training', p))]
    L = [r'\begin{table*}[t]', r'\centering', r'\small',
         r'\begin{tabular}{l' + 'r' * 7 + '}', r'\toprule',
         r' & \multicolumn{2}{c}{Davidson$\rightarrow$} & \multicolumn{2}{c}{HatEval$\rightarrow$}'
         r' & \multicolumn{2}{c}{HateXplain$\rightarrow$} & \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Baseline & HatE & HateX & Dav & HateX & Dav & HatE & Mean \\', r'\midrule']
    order = ['davidson_to_hateval', 'davidson_to_hatexplain', 'hateval_to_davidson',
             'hateval_to_hatexplain', 'hatexplain_to_davidson', 'hatexplain_to_hateval']
    for name, fn in fams:
        cells, means = [], []
        for p in order:
            v = fn(p)
            cells.append(cell(v))
            if v:
                means.append(st.mean(v))
        L.append(f'{name} & ' + ' & '.join(cells) +
                 f' & .{round(st.mean(means)*1000):03d} \\\\' if means else '---')
    L += [r'\bottomrule', r'\end{tabular}',
          r'\caption{Prior-work unsupervised adaptation baselines, run in our harness on our '
          r'splits with the same encoder, class-weighted objective, and seeds (42/43/44). Cells are '
          r'target-test AUC, mean\,$\pm$\,standard deviation across seeds. None of these baselines '
          r'uses target labels or the LLM signal. $^{\ddagger}$Multi-source pooling is '
          r'leave-one-dataset-out: it trains on the two corpora other than the target, so its value '
          r'depends only on the target and is identical for both transfers into that target.}',
          r'\label{tab:app-baselines}', r'\end{table*}']
    return '\n'.join(L)


# ---------- B. seed standard deviations ----------
def table_b():
    ps = pd.read_csv(f'{UPD}/full_pure_st.csv')
    h = pd.read_csv(f'{UPD}/full_hybrid.csv')

    def st_final(arm, pair):
        g = ps[(ps.pair == pair) & (ps.arm == arm)]
        out = []
        for _, gs in g.groupby('seed'):
            v = gs.dropna(subset=['auc'])
            if len(v):
                out.append(v.sort_values('round').auc.iloc[-1])
        return out

    L = [r'\begin{table*}[t]', r'\centering', r'\small',
         r'\begin{tabular}{l' + 'r' * 7 + '}', r'\toprule',
         r' & \multicolumn{2}{c}{Davidson$\rightarrow$} & \multicolumn{2}{c}{HatEval$\rightarrow$}'
         r' & \multicolumn{2}{c}{HateXplain$\rightarrow$} & \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Policy & HatE & HateX & Dav & HateX & Dav & HatE & Mean \\', r'\midrule',
         r'\multicolumn{8}{l}{\emph{Zero-human-label policies} (Table~\ref{tab:free-results})} \\']
    order = ['davidson_to_hateval', 'davidson_to_hatexplain', 'hateval_to_davidson',
             'hateval_to_hatexplain', 'hatexplain_to_davidson', 'hatexplain_to_hateval']
    for arm, name in [('bert_conf', 'BERT ST'), ('jsd_agree', 'Agreement ST'),
                      ('llama_conf', 'LLM distill')]:
        cells, means = [], []
        for p in order:
            v = st_final(arm, p)
            cells.append(cell(v))
            means.append(st.mean(v))
        L.append(f'{name} & ' + ' & '.join(cells) + f' & .{round(st.mean(means)*1000):03d} \\\\')

    L += [r'\midrule',
          r'\multicolumn{8}{l}{\emph{Hybrid at 2{,}000 purchased labels} (Table~\ref{tab:paid-results})} \\']
    for al, name in [('random', 'Hybrid (random)'), ('bert_entropy', 'Hybrid (BERT entropy)'),
                     ('jsd', 'Hybrid (JSD)'), ('kld', 'Hybrid (symmetric KL)')]:
        cells, means = [], []
        for p in order:
            v = h[(h.pair == p) & (h.st_arm == 'llama_conf') &
                  (h.al_arm == al) & (h.n_gold == 2000)].auc.tolist()
            cells.append(cell(v))
            means.append(st.mean(v))
        L.append(f'{name} & ' + ' & '.join(cells) + f' & .{round(st.mean(means)*1000):03d} \\\\')

    L += [r'\bottomrule', r'\end{tabular}',
          r'\caption{Seed-level variability. Every trainable condition is repeated with seeds '
          r'42, 43, and 44; cells give the mean and standard deviation across those runs, and the '
          r'final column the mean across the six transfers. Source-only BERT and raw LLaMA are '
          r'deterministic given a transfer and carry no seed variance. Two BERT-ST cells '
          r'(HatEval-source transfers) report the unadapted source model, since no target example '
          r'passed the confidence filter.}',
          r'\label{tab:app-seeds}', r'\end{table*}']
    return '\n'.join(L)


if __name__ == '__main__':
    print('% ===== Appendix A: prior-work baselines =====')
    print(table_a())
    print('\n% ===== Appendix B: seed standard deviations =====')
    print(table_b())
