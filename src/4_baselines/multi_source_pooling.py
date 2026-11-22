#!/usr/bin/env python3
"""
MULTI-SOURCE POOLING baseline -- i.e. Antypas & Camacho-Collados's (2023) actual method.

WHY THIS IS THE RIGHT BASELINE TO ADD
  Our paper currently compares against Antypas's *protocol* (train on one corpus, test on
  another) but never against his *contribution*, which is dataset pooling: "combining hate
  speech detection datasets can contribute to the development of robust hate speech detection
  models. This robustness holds even when controlling by data size and compared with the best
  individual datasets." (Antypas & Camacho-Collados 2023, WOAH.)
  Karan & Snajder (2018, ALW2) report the same effect independently -- Daume III's
  "frustratingly simple" domain adaptation "in most cases improves the results over in-domain
  training, especially when used to augment a smaller dataset with a larger one".

  So this is a *cited, hate-speech-native, zero-target-label* baseline that our paper is
  missing, and it is the cheapest one available: no new algorithm, only different training data.

PROTOCOL
  For a target dataset T, train on the pooled train splits of the OTHER TWO corpora
  (leave-one-dataset-out), then evaluate on T's test split.
    target=hateval    -> train on davidson + hatexplain
    target=davidson   -> train on hateval  + hatexplain
    target=hatexplain -> train on davidson + hateval
  Nothing from the target is used -- not its labels, not even its unlabeled pool. So this is a
  strictly *domain-generalization* baseline: it sees LESS target information than our
  zero-label arms (which do use the unlabeled target pool). We state that when reporting it.

CLEAN COMPARISON
  Identical supervised recipe to M0 and to every other arm: source_bert.train_bert
  (3 epochs, AdamW lr 2e-5 wd 0.01, class-weighted CE, linear schedule + 10% warmup, batch 64,
  max_len 512), starting from bert-base-uncased. The ONLY change is which rows are in the
  training set.

  We report BOTH variants, because Antypas's claim is specifically that pooling wins even at
  matched size:
    pooled-full      : all rows from both source corpora
    pooled-matched   : subsampled to the size of the single best source corpus, so the
                       comparison controls for training-set size (his "controlling by data
                       size" condition)

USAGE
  LABELER=llama3raw python -u src/4_baselines/multi_source_pooling.py --target hateval --seeds 42 43 44
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, json, time, argparse, tempfile
import numpy as np
import pandas as pd
import torch

from source_bert import (            # noqa: E402
    train_bert, predict_probs, calculate_das_scores)
from data_loading import (  # noqa: E402
    load_and_merge_data, split_and_prepare_datasets)
from transformers import BertForSequenceClassification    # noqa: E402
from sklearn.metrics import roc_auc_score, f1_score, recall_score  # noqa: E402

SIG = 'data/full/signals'
DATASETS = ('davidson', 'hateval', 'hatexplain')


def full_metrics(y, p):
    y = np.asarray(y).astype(int)
    yhat = (p >= 0.5).astype(int)
    minority = int(np.argmin(np.bincount(y, minlength=2)))
    return {'auc': float(roc_auc_score(y, p)),
            'macro_f1': float(f1_score(y, yhat, average='macro')),
            'minority_recall': float(recall_score(y, yhat, pos_label=minority)),
            'n': int(len(y))}


def splits(ds):
    tr, va, te = split_and_prepare_datasets(load_and_merge_data(dataset=ds))
    return tr, va, te


def official_hateval_test():
    d = pd.read_csv(f'{SIG}/log_2_llama3raw_hateval_labeled.csv', low_memory=False)
    return d[d['split'] == 'test'].copy().reset_index(drop=True)


def fresh_bert_state(path):
    """bert-base-uncased as a .pth state_dict so train_bert can start from it unchanged."""
    m = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    torch.save(m.state_dict(), path)
    del m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=DATASETS)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--out-dir', default='results/baselines/multi_source_pooling')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sources = [d for d in DATASETS if d != args.target]

    src_trains = {s: splits(s)[0][['data', 'label']].copy() for s in sources}
    _, _, test = splits(args.target)
    test = calculate_das_scores(test)
    off = official_hateval_test() if args.target == 'hateval' else None

    sizes = {s: len(df) for s, df in src_trains.items()}
    pooled_full = pd.concat(list(src_trains.values()), ignore_index=True)
    matched_n = max(sizes.values())          # size of the single best (largest) source corpus
    print(f'[target={args.target}] sources={sources} sizes={sizes} '
          f'pooled_full={len(pooled_full)} matched_to={matched_n} test={len(test)}'
          + (f' official={len(off)}' if off is not None else ''), flush=True)

    per_seed = {}
    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'pooled_{args.target}_s{seed}.json')
        if os.path.exists(out_f):
            per_seed[seed] = json.load(open(out_f)); print(f'  seed {seed}: cached', flush=True)
            continue

        rec = {'target': args.target, 'sources': sources, 'seed': seed,
               'source_sizes': sizes, 'method': 'multi-source pooling (Antypas-style LODO)'}
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, 'base.pth')
            fresh_bert_state(ck)

            for variant, train_df in (
                    ('pooled_full', pooled_full),
                    ('pooled_matched', pooled_full.sample(n=min(matched_n, len(pooled_full)),
                                                          random_state=seed))):
                print(f'  seed {seed} [{variant}] n={len(train_df)} training ...', flush=True)
                t0 = time.time()
                M, tok = train_bert(train_df.reset_index(drop=True), ck, device, seed)
                r = {'n_train': int(len(train_df)), 'sec': round(time.time() - t0, 1),
                     'our_split': full_metrics(test['label'].values,
                                               predict_probs(M, test, tok, device))}
                if off is not None:
                    r['official_split'] = full_metrics(
                        off['label'].values, predict_probs(M, off, tok, device))
                rec[variant] = r
                del M
                if device == 'cuda':
                    torch.cuda.empty_cache()
                msg = (f"    {variant}: AUC={r['our_split']['auc']:.4f} "
                       f"macroF1={r['our_split']['macro_f1']*100:.1f}")
                if off is not None:
                    msg += (f" | OFFICIAL AUC={r['official_split']['auc']:.4f} "
                            f"macroF1={r['official_split']['macro_f1']*100:.1f}")
                print(msg + f"  ({r['sec']}s)", flush=True)

        json.dump(rec, open(out_f, 'w'), indent=2)
        per_seed[seed] = rec

    good = list(per_seed.values())

    def agg(variant, split, key):
        v = [r[variant][split][key] for r in good if variant in r and split in r[variant]]
        return (float(np.mean(v)), float(np.std(v))) if v else (float('nan'), float('nan'))

    summary = {'target': args.target, 'sources': sources, 'n_seeds': len(good)}
    for variant in ('pooled_full', 'pooled_matched'):
        summary[variant] = {'our_split': {k: agg(variant, 'our_split', k)
                                          for k in ('auc', 'macro_f1', 'minority_recall')}}
        if off is not None:
            summary[variant]['official_split'] = {
                k: agg(variant, 'official_split', k)
                for k in ('auc', 'macro_f1', 'minority_recall')}
    json.dump(summary, open(os.path.join(args.out_dir, f'SUMMARY_{args.target}.json'), 'w'),
              indent=2)

    print('\n' + '=' * 78)
    print(f'MULTI-SOURCE POOLING -> target {args.target}   (train on {" + ".join(sources)})')
    print(f'n_seeds={len(good)}   zero target information used (not even the unlabeled pool)')
    for variant in ('pooled_full', 'pooled_matched'):
        m, s = agg(variant, 'our_split', 'auc'); f, fs = agg(variant, 'our_split', 'macro_f1')
        print(f'  {variant:16} our split : AUC {m:.4f}+-{s:.4f}  macroF1 {f*100:.1f}+-{fs*100:.1f}')
        if off is not None:
            m, s = agg(variant, 'official_split', 'auc')
            f, fs = agg(variant, 'official_split', 'macro_f1')
            print(f'  {variant:16} OFFICIAL  : AUC {m:.4f}+-{s:.4f}  macroF1 {f*100:.1f}+-{fs*100:.1f}')
    if off is not None:
        print('  (published, official HatEval test, zero human labels: '
              'Bose no-adapt 51.3, best UDA 51.4, Antypas 55.0)')
    print('=' * 78)


if __name__ == '__main__':
    main()
