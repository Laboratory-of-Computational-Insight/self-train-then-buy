"""Stage 1 — corpus preprocessing + reproducible train/val/test split.

Binarizes the three source corpora and assigns a deterministic split:
  • Davidson / HateXplain — a 50/30/20 split with random_state=42 (no standard split exists for Davidson;
    HateXplain's official split is not used).
  • HatEval — built from the ORIGINAL SemEval-2019 English files (dev + train + test concatenated), then the
    same 50/30/20 split.  (The paired active-learning experiments further re-split HatEval's training portion into
    2000/5000/2000 — pinned by the shipped data/full/hateval_100625_run_run_* files; see PIPELINE.md.)

Binarization (hate = 1):
  • Davidson  : hate_speech>0 AND class!=2 ; rows with (class==1 AND label==0) are dropped (ambiguous offensive).
  • HateXplain: majority annotator label 'hatespeech' (>1 of 3) ; rows with offensive>1 dropped.
  • HatEval   : the provided HS label.

Outputs datasets/<ds>/<ds>_process_labeled.csv with columns [data, label, hate_group_prec, split].

  python src/1_data/binarize_and_split.py --datasets-dir datasets
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.5      # first split: 50% train / 50% temp
VAL_SIZE = 0.4       # second split of temp: 60% val / 40% test  ->  overall 50/30/20


def split_dataset(df, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=SEED):
    """Deterministic 50/30/20 split; returns df with a `split` column in {train,val,test}."""
    cols = ['data', 'label', 'hate_group_prec']
    tr, tmp = train_test_split(df[cols], test_size=test_size, random_state=random_state,
                               stratify=None)
    va, te = train_test_split(tmp, test_size=val_size, random_state=random_state, stratify=None)
    tr, va, te = tr.copy(), va.copy(), te.copy()
    tr['split'], va['split'], te['split'] = 'train', 'val', 'test'
    return pd.concat([tr, va, te], ignore_index=True)


def prep_davidson(raw):
    d = raw.copy()
    d['label'] = 0
    d.loc[(d['hate_speech'] > 0) & (d['class'] != 2), 'label'] = 1
    d = d.drop(d[(d['class'] == 1) & (d['label'] == 0)].index)                 # drop ambiguous offensive
    d['hate_group_prec'] = np.float16((d['hate_speech'] + d['offensive_language']) / d['count'])
    return d[['tweet', 'label', 'hate_group_prec']].rename(columns={'tweet': 'data'})


def prep_hatexplain(raw_json):
    d = raw_json.T
    for lab in ['normal', 'hatespeech', 'offensive']:
        d[lab] = d['annotators'].apply(lambda x: sum(1 for a in x if a['label'] == lab))
    d['data'] = d['post_tokens'].apply(lambda x: ' '.join(x))
    d['label'] = 0
    d.loc[d['hatespeech'] > 1, 'label'] = 1
    d = d.drop(d[d['offensive'] > 1].index)                                    # drop ambiguous offensive
    d['hate_group_prec'] = np.float16((d['hatespeech'] + d['offensive']) / 3)
    return d[['data', 'label', 'hate_group_prec']]


def prep_hateval(dev, train, test):
    d = pd.concat([dev, train, test], ignore_index=True)                       # original SemEval-2019 EN
    d['hate_group_prec'] = -1
    return d[['text', 'HS', 'hate_group_prec']].rename(columns={'text': 'data', 'HS': 'label'})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets-dir', default='datasets')
    a = ap.parse_args()
    dd = a.datasets_dir

    jobs = {
        'davidson': lambda: prep_davidson(pd.read_csv(f'{dd}/davidson/davidson_data.csv')),
        'hatexplain': lambda: prep_hatexplain(pd.read_json(f'{dd}/hatexplain/hatexplain_dataset.json')),
        'hateval': lambda: prep_hateval(pd.read_csv(f'{dd}/hateval/hateval2019_en_dev.csv'),
                                        pd.read_csv(f'{dd}/hateval/hateval2019_en_train.csv'),
                                        pd.read_csv(f'{dd}/hateval/hateval2019_en_test.csv')),
    }
    for ds, build in jobs.items():
        binarized = build()
        split = split_dataset(binarized)
        out = f'{dd}/{ds}/{ds}_process_labeled.csv'
        os.makedirs(os.path.dirname(out), exist_ok=True)
        split.to_csv(out, index=False)
        vc = split['split'].value_counts().to_dict()
        print(f'{ds:11} n={len(split):6d}  split={vc}  pos-rate={split.label.mean():.3f}  -> {out}', flush=True)


if __name__ == '__main__':
    main()
