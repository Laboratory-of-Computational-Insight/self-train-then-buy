#!/usr/bin/env python3
"""Table 1 (dataset statistics) from the shipped split files: examples per split and the hate rate of the test set.

  Davidson, HateXplain: data/textfree/log_2_llama3raw_<ds>_labeled.csv (the teacher file; one row per example)
  HatEval:              data/textfree/hateval_100625_run_run_{train,val,test}.csv (the 2,000 / 5,000 / 2,000 re-split)

`split`: train = source training split, val = adaptation pool, test = test set. 'unique texts' counts distinct texts
(by SHA-1); HateXplain contains repeated texts. The source-BERT file hatexplain_labeled_bert.csv has one more pool row
(post 27545060_gab) than the teacher file. With --corpora, also prints the Davidson statistic of Sec. 4.1 (share of
hate examples whose majority label is 'offensive'), which needs the annotator counts of the original corpus.

    python src/6_analysis/dataset_table.py [--corpora data/corpora]
"""
import argparse
import os

import pandas as pd

T = 'data/textfree'
FILES = {'Davidson': [f'{T}/log_2_llama3raw_davidson_labeled.csv'],
         'HatEval': [f'{T}/hateval_100625_run_run_{s}.csv' for s in ('train', 'val', 'test')],
         'HateXplain': [f'{T}/log_2_llama3raw_hatexplain_labeled.csv']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpora', default=None)
    a = ap.parse_args()
    print('| Dataset | Train | Adaptation pool | Test | Test hate (%) | unique texts (train / pool / test) |')
    print('|---|---|---|---|---|---|')
    for name, files in FILES.items():
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        n = {s: int((d.split == s).sum()) for s in ('train', 'val', 'test')}
        u = {s: int(d[d.split == s].data__sha1.nunique()) for s in ('train', 'val', 'test')}
        hate = 100 * d[d.split == 'test'].label.mean()
        print(f'| {name} | {n["train"]:,} | {n["val"]:,} | {n["test"]:,} | {hate:.1f} '
              f'| {u["train"]:,} / {u["val"]:,} / {u["test"]:,} |')
    if a.corpora:
        r = pd.read_csv(f'{a.corpora}/davidson/labeled_data.csv')
        r['label'] = ((r.hate_speech > 0) & (r['class'] != 2)).astype(int)
        r = r.drop(r[(r['class'] == 1) & (r.label == 0)].index)            # binarization of src/1_data/binarize_and_split.py
        h = r[r.label == 1]
        print(f'\nDavidson: {100 * (h["class"] == 1).mean():.1f}% of the {len(h):,} hate examples have majority label '
              f'offensive and at least one hate vote.')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    main()
