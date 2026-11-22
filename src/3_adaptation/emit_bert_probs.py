"""Stage 2c — emit the BERT-probability CSV (`<ds>_labeled_bert.csv`) from a trained M0 checkpoint.

Reuses the harness predict path (`predict_probs`) so the output format matches the shipped files exactly:
columns data, label, split, probability_class_0, probability_class_1, predicted_label.

Only needed for a full from-scratch run — the fast path ships these CSVs already. Requires the M0 checkpoint
(build it first with `train_source_bert.py`, or use the shipped one).

  python src/3_adaptation/emit_bert_probs.py --dataset davidson
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import argparse
import os
import sys

import pandas as pd
import torch

from source_bert import load_base_model, resolve_base_model, predict_probs   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=['davidson', 'hateval', 'hatexplain'])
    ap.add_argument('--source-csv', default=None,
                    help='text+label+split source (default: data/full/log_2_llama_<ds>_labeled.csv)')
    ap.add_argument('--out', default=None, help='default: data/full/<ds>_labeled_bert.csv')
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = resolve_base_model(a.dataset)
    print(f'M0 checkpoint: {ckpt}', flush=True)
    model, tok = load_base_model(ckpt, device)

    src = a.source_csv or f'data/full/log_2_llama_{a.dataset}_labeled.csv'
    df = pd.read_csv(src)
    p1 = predict_probs(model, df, tok, device)             # P(class 1), aligned to df rows
    df['probability_class_1'] = p1
    df['probability_class_0'] = 1.0 - p1
    df['predicted_label'] = (p1 >= 0.5).astype(int)

    out = a.out or f'data/full/{a.dataset}_labeled_bert.csv'
    cols = ['data', 'label', 'split', 'probability_class_0', 'probability_class_1', 'predicted_label']
    df[cols].to_csv(out, index=False)
    print(f'wrote {out}  ({len(df)} rows)', flush=True)


if __name__ == '__main__':
    main()
