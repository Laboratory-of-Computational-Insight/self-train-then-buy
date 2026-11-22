"""Rebuild the M0 base BERT checkpoints (source-only) that the adaptation experiments start from.
Recipe (recovered, docs/methods_provenance.md): bert-base-uncased, hidden_dropout_prob=0.3, class-weighted
CrossEntropy, lr 2e-5, linear schedule + 10% warmup, max_len 512; trained on the dataset's `split=='train'` rows
ONLY (no target data, no LLaMA labels). Default epochs=3, batch_size=64 → writes {ds}/{ds}_base_bs64.pth.

  GPU:  python src/3_adaptation/train_source_bert.py --dataset davidson --epochs 3 --batch-size 64

NOTE: the original Feb-2026 checkpoints predate the repo; this reproduces the *recipe*, not a bit-exact checkpoint.
`resolve_base_model` prefers `_bs64.pth`, then `_bs32.pth`.
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import argparse, os, sys, contextlib, io
from data_loading import load_and_merge_data, split_and_prepare_datasets
from bert_training import train_only_and_save

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['davidson', 'hateval', 'hatexplain'])
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--batch-size', type=int, default=64)
a = ap.parse_args()

with contextlib.redirect_stdout(io.StringIO()):
    data = load_and_merge_data(dataset=a.dataset)
    train, _, _ = split_and_prepare_datasets(data)          # source-only train split
print(f"[train_source_bert] {a.dataset}: {len(train)} train rows · epochs={a.epochs} · bs={a.batch_size}", flush=True)

outdir = os.path.join('models/source_bert', a.dataset); os.makedirs(outdir, exist_ok=True)
name = os.path.join(outdir, f"{a.dataset}_base_bs{a.batch_size}")   # train_only_and_save appends '.pth'
train_only_and_save(name, train, disable_bar=True, epochs=a.epochs, batch_size=a.batch_size)
print(f"[train_source_bert] wrote {name}.pth", flush=True)
