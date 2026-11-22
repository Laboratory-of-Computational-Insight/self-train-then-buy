#!/usr/bin/env python3
"""Table 3 (zero-human-label policies) for every teacher, from the shipped run outputs.

Per transfer, means over seeds 42-44: source BERT (round 0), raw teacher (mean of the ten prompt probabilities on the
target test split), BERT ST (`bert_conf`, final of six rounds), agreement ST (`jsd_agree`, final round), LLM
distillation (`llama_conf`), and the best zero-label policy. BERT ST does not use the teacher, so its values come from
the LLaMA-3 runs for every teacher; where it did not start (no target example passed tau), the cell equals source BERT. Same definitions as src/6_analysis/results_summary.py.

    python src/6_analysis/zero_label_table.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import results_summary as S  # noqa: E402

PAIRS = ['davidson_to_hateval', 'hateval_to_davidson', 'davidson_to_hatexplain', 'hatexplain_to_davidson',
         'hateval_to_hatexplain', 'hatexplain_to_hateval']


def f3(x):
    return '--' if x is None or np.isnan(x) else f'{x:.3f}'.replace('0.', '.', 1)


def main():
    llama_dir = dict((tag, d) for _, tag, d in S.TEACHERS)['llama3raw']
    for name, tag, d in S.TEACHERS:
        print(f'\n# Table 3, {name} teacher\n')
        print('| Transfer | Source BERT | Raw teacher | BERT ST | Agreement ST | LLM distill | Best zero-label |')
        print('|---|---|---|---|---|---|---|')
        cols = []
        for p in PAIRS:
            R_ = S.load_runs(d, p)
            if not R_:
                print(f'| {p} | (not run) | | | | | |'); continue
            src = float(np.mean([r['pure_st']['llama_conf']['traj'][0]['auc'] for r in R_]))
            raw = S.raw_auc(tag, p.split('_to_')[1])
            bst = S.mean_last(S.load_runs(llama_dir, p), 'bert_conf')[0]
            started = bst is not None
            if not started:                     # no target example passed tau: self-training did not start
                bst = src
            agr = S.mean_last(R_, 'jsd_agree')[0]
            dis = S.mean_last(R_, 'llama_conf')[0]
            cand = {'raw teacher': raw, 'agreement ST': agr, 'LLM distill': dis, 'source BERT': src}
            best = max((k for k in cand if cand[k] is not None), key=lambda k: cand[k])
            cols.append((src, raw, bst, agr, dis, cand[best]))
            print(f'| {p} | {f3(src)} | {f3(raw)} | {f3(bst)}{"" if started else "†"} | {f3(agr)} | {f3(dis)} '
                  f'| {f3(cand[best])} ({best}) |')
        m = [float(np.mean([c[i] for c in cols if c[i] is not None])) for i in range(6)]
        print(f'| mean | {f3(m[0])} | {f3(m[1])} | {f3(m[2])} | {f3(m[3])} | {f3(m[4])} | {f3(m[5])} (per-transfer best) |')
    print('\n† BERT self-training did not start (no target example passed the 0.85 threshold): the cell equals '
          'source BERT, as in the paper.')


def teacher_errors():
    """Sec. 5.2: share of confident pool examples (c_q >= 0.85) whose raw LLaMA-3 label is wrong."""
    import pandas as pd
    print('\n# LLaMA-3 pseudo-label errors among confident pool examples (c_q(x) >= 0.85)\n')
    print('| Target | pool | confident | wrong among confident |')
    print('|---|---|---|---|')
    for ds in ('davidson', 'hateval', 'hatexplain'):
        if ds == 'hateval':
            d = pd.read_csv(f'{S.D}/hateval_llama3raw_run_run_val.csv'); q = d.llama_prob_1
        else:
            d = pd.read_csv(f'{S.D}/log_2_llama3raw_{ds}_labeled.csv'); d = d[d.split == 'val']; q = d.prob_log_1
        conf = np.maximum(q, 1 - q) >= 0.85
        wrong = (q >= 0.5).astype(int) != d.label
        print(f'| {ds} | {len(d):,} | {int(conf.sum()):,} | {100 * wrong[conf].mean():.1f}% |')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
    teacher_errors()
