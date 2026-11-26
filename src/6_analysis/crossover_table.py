#!/usr/bin/env python3
"""Generate the LLaMA-3 crossover table from the saved runs.

At each budget, compare the highest mean AUC across both hybrid first stages
against the strongest zero-human-label policy. The arm that crosses first can
differ from the arm with the highest AUC at 2,000 labels.

    python3 src/6_analysis/crossover_table.py         # LaTeX to stdout
    python3 src/6_analysis/crossover_table.py --audit # crossover and winner by transfer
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
# The paper compares five distillation arms and four agreement self-training arms.
# The random-matched runs are oracle controls.
DISTILL_ARMS = ['llama_conf__random', 'llama_conf__bert_entropy', 'llama_conf__jsd',
                'llama_conf__kld', 'llama_conf__llama_entropy']
ARMS = DISTILL_ARMS + ['jsd_agree__random', 'jsd_agree__bert_entropy',
                       'jsd_agree__jsd', 'jsd_agree__kld']
PRETTY = {'random': 'random', 'bert_entropy': 'BERT entropy', 'jsd': 'JSD',
          'kld': 'symmetric KL', 'llama_entropy': 'LLaMA entropy'}
RESULTS = 'results/zero_label_and_hybrid/llama3raw'


def arm_label(arm):
    first_stage, rule = arm.split('__')
    stage = {'llama_conf': 'LLM distill', 'jsd_agree': 'Agreement ST'}[first_stage]
    return f'{stage} + {PRETTY[rule]}'


def printed_gain(hybrid_auc, reference_auc):
    """Subtract the AUC values displayed in the per-transfer row."""
    return round(round(hybrid_auc, 3) - round(reference_auc, 3), 3)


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
            cross_arm=arm_label(cross_arm) if cross_arm else None,
            margin=env[bx] - ref if bx else None,
            at2k=env[max(budgets)],
            top_arm=arm_label(top),
            gain=printed_gain(env[max(budgets)], ref),
        ))
    return rows


def audit(rows):
    print('CONSISTENCY AUDIT\n')
    transfer_width = max(len(row['label']) for row in rows)
    print(f"{'transfer':{transfer_width}s} {'Bx':>5s} {'crossing arm':32s} {'best @2k arm':32s} {'margin@Bx':>10s}")
    for r in rows:
        flag = '' if r['cross_arm'] == r['top_arm'] else '   <- different arms'
        print(f"{r['label']:{transfer_width}s} {r['bx']:>5d} {r['cross_arm']:32s} {r['top_arm']:32s} "
              f"{r['margin']:>+10.4f}{flag}")

    mismatched = sum(r['cross_arm'] != r['top_arm'] for r in rows)
    print(f"\n  crossings with a different arm than the 2,000-label winner: {mismatched}")
    thin = [r for r in rows if r['margin'] < 0.001]
    print(f"  crossings with margin < 0.001: {len(thin)}")
    for r in thin:
        print(f"    {r['key']} at {r['bx']} ({r['margin']:+.5f})")

    mean_at2k = st.mean(r['at2k'] for r in rows)
    print(f"\n  mean @2k        = {mean_at2k:.8f} (displayed as {mean_at2k:.3f})")
    print(f"  mean reference  = {st.mean(r['ref'] for r in rows):.8f}")
    print(f"  mean gain       = {st.mean(r['gain'] for r in rows):+.3f} (mean of printed per-transfer gains)")


def latex(rows):
    L = [r'\begin{table*}[t]', r'\centering', r'\small',
         r'\begin{tabular}{llrrrrl}', r'\toprule',
         r'Source $\rightarrow$ target & Best zero-label & AUC & $B_{\times}$ & '
         r'Crossing arm & Hybrid @2k$^{\dagger}$ & Gain @2k$^{\dagger}$ \\', r'\midrule']
    for i, r in enumerate(rows):
        if i in (2, 4):
            L.append(r'\midrule')
        L.append(f"{r['label']} & {r['ref_name']} & \\underline{{{r['ref']:.3f}}} & "
                 f"{r['bx']:,} & {r['cross_arm']} & \\textbf{{{r['at2k']:.3f}}} & "
                 f"\\textbf{{{r['gain']:+.3f}}} \\\\".replace('0.', '.'))
    mean_at2k = st.mean(r['at2k'] for r in rows)
    mean_ref = st.mean(r['ref'] for r in rows)
    mean_gain = st.mean(r['gain'] for r in rows)
    L += [r'\midrule',
          (f"Mean & Pairwise best & \\underline{{{mean_ref:.3f}}} & --- & --- & "
           f"\\textbf{{{mean_at2k:.3f}}} & \\textbf{{{mean_gain:+.3f}}} \\\\").replace('0.', '.'),
          r'\bottomrule', r'\end{tabular}']
    thin = [r for r in rows if r['margin'] < 0.001]
    thin_txt = ', '.join(f"{r['label']} at {r['bx']:,}" for r in thin)
    L += [r'\caption[Paid crossover and performance at the maximum evaluated budget]{Paid crossover and performance at '
          r'the maximum evaluated budget. \(B_{\times}\) is the first evaluated budget at which any hybrid arm exceeds the '
          r'best zero-human-label policy. The crossing column names the arm with the highest AUC at that budget. '
          r'Crossings clearing the reference by less than 0.001 (' + thin_txt + r') clear it by at least 0.001 at the '
          r'next evaluated budget. \(^{\dagger}\) Hybrid @2k takes the highest AUC per transfer across the distillation '
          r'and agreement self-training arms. The arm is selected after observing test AUC. '
          r'Gain @2k subtracts the displayed reference AUC from the displayed hybrid AUC per transfer. '
          r'The mean gain averages those differences.}',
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
