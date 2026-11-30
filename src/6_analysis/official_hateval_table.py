#!/usr/bin/env python3
"""Original SemEval-2019 HatEval test set (2,747 texts): the 'additional evaluation' rows of Table 4.

Reads the shipped outputs of
  src/4_baselines/official_hateval_raw_teacher.py   -> results/official_hateval/raw_teacher.json
  src/4_baselines/official_hateval_zero_label.py    -> results/official_hateval/zero_label/SUMMARY_<pair>.json
  src/4_baselines/official_hateval_hybrid.py        -> results/official_hateval/hybrid/SUMMARY_<pair>_jsd.json
and prints, per HatEval-target transfer, the zero-human-label policies, the hybrid (LLM distillation + JSD) at every
budget, the crossover budget against the best zero-label policy, and the gain at 2,000 labels. Means over seeds 42-44.

    python src/6_analysis/official_hateval_table.py
"""
import json
import os

R = 'results/official_hateval'
PAIRS = ['davidson_to_hateval', 'hatexplain_to_hateval']


def f3(x):
    return f'{x:.3f}'.replace('0.', '.', 1)


def main():
    raw = json.load(open(f'{R}/raw_teacher.json'))['rows']
    print('# Original HatEval test set (2,747 texts), LLaMA-3 teacher\n')
    print('| Transfer | Source BERT | Raw LLaMA | LLM distill | Best zero-label | Hybrid @200 | @1,000 | @2,000 '
          '| B× | Gain @2,000 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for pair in PAIRS:
        m0 = raw[f'M0_{pair}__official_split']['auc']
        llama = raw['raw_llama_official']['auc']
        z = json.load(open(f'{R}/zero_label/SUMMARY_{pair}.json'))
        distill = z['official_split']['auc'][0]
        h = json.load(open(f'{R}/hybrid/SUMMARY_{pair}_jsd.json'))['by_budget']
        curve = {int(b): v['official_auc'][0] for b, v in h.items()}
        ref_name, ref = max([('Raw LLaMA', llama), ('LLM distill', distill)], key=lambda t: t[1])
        cross = next((b for b in sorted(curve) if curve[b] > ref), None)
        print(f'| {pair} | {f3(m0)} | {f3(llama)} | {f3(distill)} | {f3(ref)} ({ref_name}) | {f3(curve[200])} '
              f'| {f3(curve[1000])} | {f3(curve[2000])} | {cross if cross else ">2,000"} '
              f'| {round(curve[2000], 3) - round(ref, 3):+.3f} |'.replace('0.', '.', 1))     # paper convention: difference of printed values
    print('\nB× = first budget at which the hybrid exceeds the best zero-label policy on this test set; '
          'Source BERT = the source-only model of the transfer\'s source dataset.')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
