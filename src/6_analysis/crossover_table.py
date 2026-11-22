#!/usr/bin/env python3
"""
Generate the crossover table from the raw runs, with columns that cannot disagree.

WHY THIS SCRIPT EXISTS
  The crossover table has two columns that are computed differently and were previously
  filled by hand from two different selections:

    B_x            the first budget at which ANY deployable acquisition rule beats the
                   zero-human-label reference -- i.e. the per-budget envelope
    "best @2k arm" the rule with the highest AUC at the maximum budget

  Those are different questions and can name different rules. On Davidson->HatEval, for
  example, the envelope crosses at 400 (achieved by LLaMA entropy) while the rule that
  wins at 2,000 labels is JSD, which does not cross until 800. Reading across the row
  then suggests "JSD crossed at 400", which is false.

  This script emits BOTH facts explicitly -- the crossing budget and the rule that
  achieves it, alongside the 2,000-label winner -- so the row is self-describing. It also
  computes gains at full precision, so the mean gain is the difference of the printed
  means rather than the average of already-rounded cells.

USAGE
    python3 src/6_analysis/crossover_table.py                 # LaTeX to stdout
    python3 src/6_analysis/crossover_table.py --audit         # consistency report only
"""
import argparse
import collections
import glob
import json
import os
import statistics as st

PAIRS = [
    ('davidson_to_hateval',    r'Davidson $\rightarrow$ HatEval',    'Raw LLaMA',   0.799070),
    ('hateval_to_davidson',    r'HatEval $\rightarrow$ Davidson',    'LLM distill', 0.967291),
    ('davidson_to_hatexplain', r'Davidson $\rightarrow$ HateXplain', 'Raw LLaMA',   0.877456),
    ('hatexplain_to_davidson', r'HateXplain $\rightarrow$ Davidson', 'LLM distill', 0.965944),
    ('hateval_to_hatexplain',  r'HatEval $\rightarrow$ HateXplain',  'Raw LLaMA',   0.877456),
    ('hatexplain_to_hateval',  r'HateXplain $\rightarrow$ HatEval',  'Raw LLaMA',   0.799070),
]
# deployable acquisition rules (the random-matched oracle control is excluded by design)
ARMS = ['llama_conf__random', 'llama_conf__bert_entropy', 'llama_conf__jsd',
        'llama_conf__kld', 'llama_conf__llama_entropy']
PRETTY = {'random': 'random', 'bert_entropy': 'BERT entropy', 'jsd': 'JSD',
          'kld': 'symmetric KL', 'llama_entropy': 'LLaMA entropy'}
RESULTS = 'results/zero_label_and_hybrid/llama3raw'


def load(results_dir):
    """pair -> arm -> budget -> mean AUC over seeds."""
    raw = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob(os.path.join(results_dir, '*.json')):
        d = json.load(open(f))
        for arm, rec in d.get('hybrid', {}).items():
            for r in rec.get('phase2', []):
                if r.get('auc') is not None:
                    raw[(d['pair'], arm)][r['n_gold']].append(r['auc'])
    out = collections.defaultdict(dict)
    for (pair, arm), by_b in raw.items():
        out[pair][arm] = {b: st.mean(v) for b, v in by_b.items()}
    return out


def analyse(curves):
    rows = []
    for key, label, ref_name, ref in PAIRS:
        arms = {a: curves[key][a] for a in ARMS if a in curves[key]}
        budgets = sorted({b for c in arms.values() for b in c})
        env = {b: max(c[b] for c in arms.values() if b in c) for b in budgets}
        bx = next((b for b in budgets if env[b] > ref), None)
        cross_arm = max((a for a in arms if bx in arms[a]), key=lambda a: arms[a][bx]) if bx else None
        top = max(arms, key=lambda a: arms[a][max(budgets)])
        rows.append(dict(
            key=key, label=label, ref_name=ref_name, ref=ref, bx=bx,
            cross_arm=PRETTY[cross_arm.split('__')[1]] if cross_arm else None,
            margin=env[bx] - ref if bx else None,
            at2k=env[max(budgets)],
            top_arm=PRETTY[top.split('__')[1]],
            gain=env[max(budgets)] - ref,
        ))
    return rows


def audit(rows):
    print('CONSISTENCY AUDIT\n')
    print(f"{'transfer':30s} {'Bx':>5s} {'crossing rule':>15s} {'best @2k rule':>15s} {'margin@Bx':>10s}")
    mismatched = []
    for r in rows:
        flag = '' if r['cross_arm'] == r['top_arm'] else '   <- different rules'
        if flag:
            mismatched.append(r['key'])
        print(f"{r['label'][:30]:30s} {r['bx']:>5d} {r['cross_arm']:>15s} {r['top_arm']:>15s} "
              f"{r['margin']:>+10.4f}{flag}")
    thin = [r for r in rows if r['margin'] < 0.001]
    print(f"\n  rows where the crossing rule differs from the 2,000-label winner: {len(mismatched)}")
    if mismatched:
        print(f'    {", ".join(mismatched)}')
        print('    -> the table must say so, or a reader will attribute Bx to the named arm')
    print(f"  crossings with margin < 0.001: {len(thin)}")
    for r in thin:
        print(f"    {r['key']} at {r['bx']} ({r['margin']:+.5f})")
    mean_at2k = st.mean(r['at2k'] for r in rows)
    mean_ref = st.mean(r['ref'] for r in rows)
    print(f"\n  mean @2k        = {mean_at2k:.4f}")
    print(f"  mean reference  = {mean_ref:.4f}")
    print(f"  mean gain       = {mean_at2k - mean_ref:+.4f}   <- difference of the printed means")
    print(f"  (averaging rounded per-pair gains would give "
          f"{st.mean(round(r['at2k'],3) - round(r['ref'],3) for r in rows):+.4f}, which is NOT self-consistent)")


def latex(rows):
    L = [r'\begin{table*}[t]', r'\centering', r'\small',
         r'\begin{tabular}{llrrrrl}', r'\toprule',
         r'Source $\rightarrow$ target & Best zero-label & AUC & $B_{\times}$ & '
         r'Crossing rule & Hybrid @2k$^{\dagger}$ & Gain @2k$^{\dagger}$ \\', r'\midrule']
    for i, r in enumerate(rows):
        if i in (2, 4):
            L.append(r'\midrule')
        L.append(f"{r['label']} & {r['ref_name']} & \\underline{{{r['ref']:.3f}}} & "
                 f"{r['bx']:,} & {r['cross_arm']} & \\textbf{{{r['at2k']:.3f}}} & "
                 f"\\textbf{{{r['gain']:+.3f}}} \\\\".replace('0.', '.'))
    mean_at2k = st.mean(r['at2k'] for r in rows)
    mean_ref = st.mean(r['ref'] for r in rows)
    L += [r'\midrule',
          (f"Mean & Pairwise best & \\underline{{{mean_ref:.3f}}} & --- & --- & "
           f"\\textbf{{{mean_at2k:.3f}}} & \\textbf{{{mean_at2k-mean_ref:+.3f}}} \\\\").replace('0.', '.'),
          r'\bottomrule', r'\end{tabular}']
    thin = [r for r in rows if r['margin'] < 0.001]
    thin_txt = '; '.join(f"{r['label']} at {r['bx']:,}" for r in thin)
    L += [r'\caption[Paid crossover and performance at the maximum evaluated budget]{Paid crossover and performance at the maximum evaluated budget. '
          r'$B_{\times}$ is the first evaluated budget at which any deployable acquisition rule '
          r'exceeds the best zero-human-label policy; the \emph{crossing rule} column names the rule '
          r'that achieves it, which need not be the rule with the highest AUC at 2{,}000 labels. '
          r'Gains are differences of full-precision values, so the mean gain equals the difference '
          rf'of the printed means. Crossings clearing the reference by less than 0.001 ({thin_txt}) '
          r'become robust at the next evaluated budget. $^{\dagger}$The Hybrid @2k and Gain @2k columns are \textbf{per-transfer oracle envelopes}: for each transfer they take the best of the five acquisition rules at 2,000 labels, chosen after observing test performance, so they are an upper bound on the family rather than a deployable recipe. The best single fixed rule reaches .906 mean (distillation + JSD); see the oracle-envelope discussion in the hybrid chapter.}',
          r'\label{tab:crossover-results}', r'\end{table*}']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=RESULTS)
    ap.add_argument('--audit', action='store_true')
    a = ap.parse_args()
    rows = analyse(load(a.results))
    if a.audit:
        audit(rows)
    else:
        print(latex(rows))


if __name__ == '__main__':
    main()
