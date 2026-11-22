#!/usr/bin/env python3
"""Table 5 (LLaMA-3 columns), the teacher-entropy row of Table 6, and the printed gains of Table 4, from the shipped
run outputs.

  results/zero_label_and_hybrid/llama3raw/<pair>_s<seed>.json   hybrid arms, hybrid.<first stage>__<rule>.phase2
  results/label_only/round_by_round/<pair>_s<seed>.json          label-only, runs.al__random.rounds

Every cell: mean over seeds 42-44 per transfer, then mean over the six transfers. Hybrid rows start from LLM
distillation (first stage `llama_conf`); "committee" = the better of JSD and symmetric KL per transfer; "best evaluated"
= per transfer and budget, the best arm. Both envelopes are printed: over either first stage (LLM distillation or
agreement self-training) and over the LLM-distillation first stage only (as in src/6_analysis/crossover_table.py).

    python src/6_analysis/acquisition_table.py
"""
import json
import os

import numpy as np

R = 'results/zero_label_and_hybrid/llama3raw'
L = 'results/label_only/round_by_round'
PAIRS = ['davidson_to_hateval', 'hateval_to_davidson', 'davidson_to_hatexplain', 'hatexplain_to_davidson',
         'hateval_to_hatexplain', 'hatexplain_to_hateval']
BUDGETS = [200, 1000, 2000]
RULES = ['random', 'bert_entropy', 'jsd', 'kld', 'llama_entropy']
DISTILL = [f'llama_conf__{r}' for r in RULES]
EITHER = DISTILL + [f'jsd_agree__{r}' for r in RULES if r != 'llama_entropy']


def f3(x):
    return f'{x:.3f}'.replace('0.', '.', 1)


def runs(pair):
    return [json.load(open(f'{R}/{pair}_s{s}.json')) for s in (42, 43, 44)]


def hybrid(pair, arm, b, agg=np.mean):
    v = [p['auc'] for r in runs(pair) for p in (r['hybrid'].get(arm, {}).get('phase2') or []) if p['n_gold'] == b]
    return agg(v) if len(v) == 3 else None


def label_only(pair, b):
    v = [x['auc'] for s in (42, 43, 44)
         for x in json.load(open(f'{L}/{pair}_s{s}.json'))['runs']['al__random']['rounds'] if x['n_labeled'] == b]
    return float(np.mean(v)) if len(v) == 3 else None


def envelope(arms, b):
    return float(np.mean([max(x for x in (hybrid(p, a, b) for a in arms) if x is not None) for p in PAIRS]))


def main():
    rows = [('Hybrid (random)', lambda b: np.mean([hybrid(p, 'llama_conf__random', b) for p in PAIRS])),
            ('Hybrid (BERT entropy)', lambda b: np.mean([hybrid(p, 'llama_conf__bert_entropy', b) for p in PAIRS])),
            ('Hybrid (committee)', lambda b: np.mean([max(hybrid(p, 'llama_conf__jsd', b), hybrid(p, 'llama_conf__kld', b))
                                                       for p in PAIRS])),
            ('Hybrid (teacher entropy)', lambda b: np.mean([hybrid(p, 'llama_conf__llama_entropy', b) for p in PAIRS])),
            ('Hybrid (best evaluated, either first stage)', lambda b: envelope(EITHER, b)),
            ('Hybrid (best evaluated, LLM-distillation first stage)', lambda b: envelope(DISTILL, b)),
            ('Label-only (random)', lambda b: np.mean([label_only(p, b) for p in PAIRS]))]
    print('# Table 5, LLaMA-3 columns: mean target-test AUC over the six transfers\n')
    print('| Policy | ' + ' | '.join(f'{b:,}' for b in BUDGETS) + ' | full precision @2,000 |')
    print('|---|' + '---|' * (len(BUDGETS) + 1))
    for name, fn in rows:
        vals = [fn(b) for b in BUDGETS]
        print(f'| {name} | ' + ' | '.join(f3(v) for v in vals) + f' | {vals[-1]:.5f} |')

    print('\n# Table 6, hybrid with the teacher-entropy rule at 2,000 labels: mean ± sample SD over seeds\n')
    cells = [(hybrid(p, 'llama_conf__llama_entropy', 2000), hybrid(p, 'llama_conf__llama_entropy', 2000,
                                                                   lambda v: float(np.std(v, ddof=1)))) for p in PAIRS]
    print('| ' + ' | '.join(PAIRS) + ' | mean |')
    print('|' + '---|' * (len(PAIRS) + 1))
    print('| ' + ' | '.join(f'{f3(m)} ±{f3(s)}' for m, s in cells) + f' | {f3(np.mean([m for m, _ in cells]))} |')

    print('\n# Table 4 convention: gains printed as differences of the printed (rounded) values\n')
    import results_summary as S                     # same reference definitions as the other tables
    print('| Transfer | best zero-label | best hybrid @2,000 (either first stage) | printed gain |')
    print('|---|---|---|---|')
    gains, refs, bests = [], [], []
    for p in PAIRS:
        rr = S.load_runs(R, p)
        cands = {'raw teacher': S.raw_auc('llama3raw', p.split('_to_')[1]),
                 'agreement ST': S.mean_last(rr, 'jsd_agree')[0], 'LLM distill': S.mean_last(rr, 'llama_conf')[0]}
        name, ref = max(((k, v) for k, v in cands.items() if v is not None), key=lambda kv: kv[1])
        best = max(x for x in (hybrid(p, a, 2000) for a in EITHER) if x is not None)
        g = round(round(best, 3) - round(ref, 3), 3)
        gains.append(g); refs.append(ref); bests.append(best)
        print(f'| {p} | {f3(ref)} ({name}) | {f3(best)} | +{f3(g)} |')
    print(f'| mean | {f3(np.mean(refs))} | {f3(np.mean(bests))} | +{f3(np.mean(gains))} (mean of printed gains) |')
    by = {}
    for p, g in zip(PAIRS, gains):
        by.setdefault(p.split('_to_')[1], []).append(g)
    print('\nPrinted gain at 2,000 labels averaged by target, in AUC points (Sec. 5.2): ' +
          ', '.join(f'{t_}: {100 * np.mean(v):.1f}' for t_, v in by.items()))

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
