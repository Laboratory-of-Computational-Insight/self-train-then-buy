"""source_bert.py — does cross-architecture DISAGREEMENT help, over single-model baselines?

This is the clean test-bed for the thesis' central question, run in two learning settings:

  mode=active  : ACTIVE LEARNING.  Which target-pool samples should we buy gold labels for?
                 Baseline acquisition uses ONLY the BERT model itself (no |p_bert - p_llama|):
                     random, least_confidence, margin, entropy, bald(MC-dropout).
                 Treatment acquisition adds the committee disagreement signal:
                     disagreement (|p_bert - p_llama|), high_conf_disagree.
                 Two acquisition regimes: static budget-sweep and iterative (model re-scores
                 the remaining pool with its CURRENT weights after each round).

  mode=self    : SELF-TRAINING (self-supervised).  Auto-label confident target samples and add
                 them to training. Baseline "target functions" use ONLY BERT (no disagreement):
                     conf_threshold(tau), margin_topk(K), entropy_threshold(c), ratio_cap(r).
                 Treatment target function adds the committee:
                     agreement (DAS >= tau, the two-model pseudo-labeling of Ludwig-style rescue).

The experiment answers "does disagreement help?" by holding everything else fixed and toggling
between a baseline arm and a disagreement arm (same pair / seed / budget / training recipe).

IMPORTANT (binary collapse): for a 2-class head, least_confidence == margin == entropy as a
RANKING (all monotone in |p-0.5|). They select identical samples and only waste GPU if run
together. The genuinely distinct single-model AL arms are {random, uncertainty, bald}.

Reuses the validated harness:
  refined_experiment1.load_domain_pair_data        -> (source_train, target_val, target_test)
  q_h_optimization_run12.{add_features, train_bert(from base, 3 ep), predict_probs,
                            load_seed_payload, save_seed_payload, per_seed_path}  (locked, restart-safe)

Output: one JSON per (pair, seed) under --out-dir, keyed cell-by-cell, skips finished cells.
Every cell reports BOTH metrics (AUC and minority-class recall), per the rigor rules.

CLI examples
------------
# AL baselines (no disagreement), both regimes:
python src/3_adaptation/source_bert.py --mode active --pair davidson_to_hateval \
    --acq random uncertainty bald --al-loop both --budgets 100 200 500 1000 --seeds 42 43

# AL: does disagreement help? add the treatment arms, same grid:
python src/3_adaptation/source_bert.py --mode active --pair davidson_to_hateval \
    --acq disagreement high_conf_disagree --al-loop static --budgets 100 200 500 1000 --seeds 42 43

# Self-training baselines (BERT-only target functions):
python src/3_adaptation/source_bert.py --mode self --pair davidson_to_hateval \
    --ssl conf_threshold margin_topk ratio_cap --Hs 0 200 1000 --tau 0.9 --topk 1000 \
    --ratio 1.0 --seeds 42 43

# Self-training: does disagreement help? the two-model agreement target function:
python src/3_adaptation/source_bert.py --mode self --pair davidson_to_hateval \
    --ssl agreement --Hs 0 200 1000 --das-tau 0.85 --seeds 42 43
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os
import sys
import time
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fcntl
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_scheduler
from sklearn.utils.class_weight import compute_class_weight
from data_loading import (
    load_and_merge_data, split_and_prepare_datasets, calculate_das_scores)
from bert_training import TextDataset

DEFAULT_OUT = 'results/source_bert'
EPS = 1e-12

# Arm registries (which names use the second model / disagreement signal).
ACQ_BASELINE = ['random', 'least_confidence', 'margin', 'entropy', 'uncertainty', 'bald']
ACQ_DISAGREE = ['disagreement', 'high_conf_disagree']
SSL_BASELINE = ['conf_threshold', 'margin_topk', 'entropy_threshold', 'ratio_cap']
SSL_DISAGREE = ['agreement']


# ---------------------------------------------------------------------------
# Harness pieces replicated VERBATIM from the validated scripts, so this file
# depends only on the data pipeline + bert_training — NOT on the seaborn-heavy
# refined_experiment1 / q_h_optimization_run12. Identical training recipe:
#   load_domain_pair_data  == refined_experiment1.load_domain_pair_data
#   add_features / train_bert (3-epoch, from base) / predict_probs == q_h_optimization_run12
#   per_seed_path / load_seed_payload / save_seed_payload (fcntl-locked) == q_h_optimization_run12
# ---------------------------------------------------------------------------
def load_domain_pair_data(source_dataset, target_dataset, das_method='absolute'):
    """-> (target_val [selection pool], target_test [eval]); both carry DAS for the treatment arms."""
    source_data = load_and_merge_data(dataset=source_dataset)
    split_and_prepare_datasets(source_data)               # validates source loads; source unused here
    target_data = load_and_merge_data(dataset=target_dataset)
    _, target_val, target_test = split_and_prepare_datasets(target_data)
    target_val = calculate_das_scores(target_val, das_method=das_method)
    target_test = calculate_das_scores(target_test, das_method=das_method)
    print(f"  Target val (pool): {len(target_val)}   Target test: {len(target_test)}", flush=True)
    return target_val, target_test


def add_features(df):
    """Attach BERT/LLaMA confidence == max(p, 1-p)."""
    df = df.copy()
    bp = df['bert_prob_1'].values
    lp = df['llama_prob_1'].values
    df['bert_confidence'] = np.maximum(bp, 1 - bp)
    df['llama_confidence'] = np.maximum(lp, 1 - lp)
    return df


def train_bert(train_df, base_model_path, device, seed, max_len=512, batch_size=64):
    """Fine-tune the source-trained base model on train_df (3 epochs, class-weighted, warmup)."""
    if len(train_df) == 0:
        raise ValueError('empty train')
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    model.load_state_dict(torch.load(base_model_path, map_location='cpu'))
    model.to(device)
    ds = TextDataset(train_df['data'].tolist(), train_df['label'].tolist(), tokenizer, max_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    labels = train_df['label'].values
    if len(np.unique(labels)) < 2:
        loss_fn = torch.nn.CrossEntropyLoss()
    else:
        cw = torch.tensor(compute_class_weight('balanced', classes=np.unique(labels), y=labels),
                          dtype=torch.float).to(device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    epochs = 3
    nsteps = len(dl) * epochs
    sched = get_scheduler('linear', optimizer=optimizer,
                          num_warmup_steps=int(0.1 * nsteps), num_training_steps=nsteps)
    model.train()
    for _ in range(epochs):
        for batch in dl:
            optimizer.zero_grad()
            logits = model(input_ids=batch['input_ids'].to(device),
                           attention_mask=batch['attention_mask'].to(device)).logits
            loss = loss_fn(logits, batch['label'].to(device))
            loss.backward()
            optimizer.step()
            sched.step()
    return model, tokenizer


def predict_probs(model, df, tokenizer, device):
    """Return P(class 1) aligned to df row order."""
    if len(df) == 0:
        return np.array([])
    ds = TextDataset(df['data'].tolist(), df['label'].tolist(), tokenizer, 512)
    dl = DataLoader(ds, batch_size=64, shuffle=False)
    model.eval()
    out = []
    with torch.no_grad():
        for batch in dl:
            logits = model(input_ids=batch['input_ids'].to(device),
                           attention_mask=batch['attention_mask'].to(device)).logits
            out.extend(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.array(out)


def per_seed_path(pair, seed, out_dir):
    return os.path.join(out_dir, f'{pair}_s{seed}.json')


def load_seed_payload(pair, seed, out_dir):
    p = per_seed_path(pair, seed, out_dir)
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    return {'pair': pair, 'seed': seed, 'runs': {},
            'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S')}


def save_seed_payload(pair, seed, payload, out_dir):
    """Multi-writer safe (different GPUs writing the same (pair,seed)): flock, reload, merge, write."""
    os.makedirs(out_dir, exist_ok=True)
    p = per_seed_path(pair, seed, out_dir)
    with open(p + '.lock', 'w') as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            existing = None
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        existing = json.load(f)
                except Exception:
                    existing = None
            if existing and 'runs' in existing:
                merged = dict(existing.get('runs', {}))
                merged.update(payload.get('runs', {}))
                payload['runs'] = merged
            tmp = p + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(payload, f, indent=2, default=str)
            os.replace(tmp, p)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def binary_entropy(p):
    """Vectorised Bernoulli entropy in bits; p = P(class 1)."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def add_acq_features(df):
    """Attach the per-sample signals every arm draws on. Single-model signals come from
    bert_prob_1; the disagreement signals additionally use llama_prob_1 (== the committee)."""
    df = add_features(df)                                  # -> bert_confidence, llama_confidence
    p1 = df['bert_prob_1'].values
    df['p1'] = p1
    df['margin'] = np.abs(2 * p1 - 1)                     # |P(1)-P(0)|; small => uncertain
    df['entropy'] = binary_entropy(p1)                   # large => uncertain
    # committee disagreement (only used by the treatment arms)
    if 'llama_prob_1' in df.columns:
        df['disagreement'] = np.abs(p1 - df['llama_prob_1'].values)
        if 'DAS' not in df.columns:
            df['DAS'] = 1 - df['disagreement']
    return df


# ---------------------------------------------------------------------------
# Model load + metrics (both AUC and minority recall, every cell)
# ---------------------------------------------------------------------------
def load_base_model(base_model_path, device):
    tok = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    model.load_state_dict(torch.load(base_model_path, map_location='cpu'))
    model.to(device)
    model.eval()
    return model, tok


def compute_metrics(y_true, probs):
    """AUC + per-class recall + minority recall + macro-F1 from P(class 1)."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    y_pred = (probs >= 0.5).astype(int)
    class_counts = np.bincount(y_true, minlength=2)
    per_class_acc = [None, None]
    for cls in (0, 1):
        m = (y_true == cls)
        per_class_acc[cls] = float((y_pred[m] == cls).mean()) if m.any() else None
    minority_class = int(np.argmin(class_counts))
    return {
        'auc': float(roc_auc_score(y_true, probs)),
        'per_class_accuracy': per_class_acc,
        'balanced_accuracy': float(np.mean([a for a in per_class_acc if a is not None]))
        if any(a is not None for a in per_class_acc) else None,
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'minority_class': minority_class,
        'minority_recall': float(recall_score(
            y_true, y_pred, labels=[minority_class], average='macro', zero_division=0)),
    }


def evaluate_model(model, tok, target_test, device):
    probs = predict_probs(model, target_test, tok, device)
    return compute_metrics(target_test['label'].values, probs)


def evaluate_base(base_model_path, target_test, device):
    """Budget-0 / round-0 baseline: source model on target test, no fine-tuning."""
    model, tok = load_base_model(base_model_path, device)
    out = evaluate_model(model, tok, target_test, device)
    del model
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# MC-dropout (BALD) — the only AL signal that is NOT a function of |p-0.5|
# ---------------------------------------------------------------------------
def mc_dropout_p1(model, df, tok, device, passes):
    """Return (passes, n) array of P(class 1) with dropout left ON (stochastic forward)."""
    ds = TextDataset(df['data'].tolist(), df['label'].tolist(), tok, 512)
    dl = DataLoader(ds, batch_size=64, shuffle=False)
    model.train()                                         # enable dropout
    out = np.zeros((passes, len(df)), dtype=float)
    with torch.no_grad():
        for t in range(passes):
            i = 0
            for batch in dl:
                logits = model(input_ids=batch['input_ids'].to(device),
                               attention_mask=batch['attention_mask'].to(device)).logits
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                out[t, i:i + len(p)] = p
                i += len(p)
    model.eval()
    return out


def bald_scores(p1_samples):
    """BALD = H(mean_t p) - mean_t H(p);  larger => more epistemic uncertainty => acquire."""
    mean_p = p1_samples.mean(axis=0)
    return binary_entropy(mean_p) - binary_entropy(p1_samples).mean(axis=0)


# ---------------------------------------------------------------------------
# Acquisition: score the pool (higher score => more want to label) and select B
# ---------------------------------------------------------------------------
def acquisition_scores(name, pool, p1, model=None, tok=None, device=None, mc_passes=20):
    """Per-sample acquisition score on `pool` (DataFrame). `p1` = current P(class 1) on pool."""
    if name == 'random':
        return None                                       # handled in select_gold
    if name in ('least_confidence', 'uncertainty'):
        return 0.5 - np.abs(p1 - 0.5)                      # == low confidence (binary)
    if name == 'margin':
        return -np.abs(2 * p1 - 1)                         # small margin => high score
    if name == 'entropy':
        return binary_entropy(p1)
    if name == 'bald':
        if model is None:
            raise ValueError('bald needs a model to run MC-dropout')
        return bald_scores(mc_dropout_p1(model, pool, tok, device, mc_passes))
    if name == 'disagreement':                            # treatment (committee)
        return pool['disagreement'].values
    if name == 'high_conf_disagree':                      # treatment (committee)
        disagree = (pool['bert_pred'].values != pool['llama_pred'].values)
        return np.where(disagree,
                        np.minimum(pool['bert_confidence'].values,
                                   pool['llama_confidence'].values), 0.0)
    raise ValueError(f'unknown acquisition: {name}')


def select_gold(pool, name, scores, B, seed, label_balanced=False):
    """Return chosen index labels. label_balanced uses gold labels (oracle, disclosed)."""
    B = min(B, len(pool))
    if B <= 0:
        return np.array([], dtype=pool.index.dtype)
    if name == 'random':
        rng = np.random.default_rng(seed)
        return rng.choice(pool.index.values, size=B, replace=False)
    order = np.argsort(-scores, kind='stable')
    if not label_balanced:
        return pool.index.values[order[:B]]
    # interleave classes by descending score until each quota is met
    labels = pool['label'].values
    quota = {0: B // 2, 1: B - B // 2}
    picked, got = [], {0: 0, 1: 0}
    for idx in order:
        c = int(labels[idx])
        if got[c] < quota[c]:
            picked.append(pool.index.values[idx]); got[c] += 1
        if len(picked) >= B:
            break
    for idx in order:                                     # top-up if a class ran dry
        if len(picked) >= B:
            break
        lab = pool.index.values[idx]
        if lab not in picked:
            picked.append(lab)
    return np.array(picked[:B], dtype=pool.index.dtype)


# ---------------------------------------------------------------------------
# Self-training target functions: choose the pseudo pool + assign labels
# ---------------------------------------------------------------------------
def pseudo_select(name, remaining, params, H):
    """Return (pool_idx, pseudo_labels[pd.Series]) for the chosen target function.
    Baseline arms label with bert_pred (single model); `agreement` is the committee arm."""
    df = remaining
    bert_conf = df['bert_confidence'].values
    if name == 'conf_threshold':
        mask = bert_conf >= params['tau']
        idx = df.index[mask]
        return idx, df.loc[idx, 'bert_pred'].astype(int)
    if name == 'entropy_threshold':                       # confident == low entropy (binary-equiv)
        mask = df['entropy'].values <= params['entropy_cutoff']
        idx = df.index[mask]
        return idx, df.loc[idx, 'bert_pred'].astype(int)
    if name == 'margin_topk':
        k = min(params['topk'], len(df))
        idx = df.index.values[np.argsort(-df['margin'].values, kind='stable')[:k]]
        return pd.Index(idx), df.loc[idx, 'bert_pred'].astype(int)
    if name == 'ratio_cap':                               # most-confident, capped at ratio*H
        k = int(params['ratio'] * H) if H > 0 else len(df)
        k = min(k, len(df))
        order = np.argsort(-bert_conf, kind='stable')
        # only keep those above the confidence floor, then cap at k
        order = [i for i in order if bert_conf[i] >= params['tau']][:k]
        idx = df.index.values[order]
        return pd.Index(idx), df.loc[idx, 'bert_pred'].astype(int)
    if name == 'agreement':                               # treatment: two-model consensus
        mask = df['DAS'].values >= params['das_tau']
        idx = df.index[mask]
        return idx, df.loc[idx, 'bert_pred'].astype(int)  # high-agreement => preds match
    raise ValueError(f'unknown ssl target function: {name}')


# ---------------------------------------------------------------------------
# One training run on an arbitrary (gold + pseudo) frame
# ---------------------------------------------------------------------------
def fit_eval(train_df, target_test, base_model_path, device, seed):
    model, tok = train_bert(train_df, base_model_path, device, seed)
    metrics = evaluate_model(model, tok, target_test, device)
    del model
    torch.cuda.empty_cache()
    return metrics


# ---------------------------------------------------------------------------
# Active learning — STATIC budget sweep (score once with the base model)
# ---------------------------------------------------------------------------
def run_al_static(target_val, target_test, base_model_path, device, acq, B, seed,
                  score_with, mc_passes, label_balanced):
    if B <= 0:
        m = evaluate_base(base_model_path, target_test, device)
        return {**m, 'arm': acq, 'loop': 'static', 'B': 0, 'gold_n': 0}
    if acq == 'bald' or score_with == 'model':
        model, tok = load_base_model(base_model_path, device)
        p1 = predict_probs(model, target_val, tok, device)
        scores = acquisition_scores(acq, target_val, p1, model, tok, device, mc_passes)
        del model; torch.cuda.empty_cache()
    else:                                                 # precomputed (source-BERT calibrated)
        p1 = target_val['p1'].values
        scores = acquisition_scores(acq, target_val, p1)
    gold_idx = select_gold(target_val, acq, scores, B, seed, label_balanced)
    gold = target_val.loc[gold_idx, ['data', 'label']]
    if gold['label'].nunique() < 2:
        return {'error': 'single class in gold', 'arm': acq, 'loop': 'static', 'B': int(B)}
    t0 = time.time()
    m = fit_eval(gold, target_test, base_model_path, device, seed)
    return {**m, 'arm': acq, 'loop': 'static', 'B': int(B),
            'gold_n': int(len(gold_idx)), 'elapsed_sec': time.time() - t0}


# ---------------------------------------------------------------------------
# Active learning — ITERATIVE (model re-scores the pool with its current weights)
# ---------------------------------------------------------------------------
def run_al_iterative(target_val, target_test, base_model_path, device, acq, budgets, seed,
                     mc_passes, label_balanced):
    """Acquire in cumulative rounds at the budget breakpoints; each round the model trained on
    the cumulative labeled set scores the remaining pool for the next batch. Returns one cell
    per budget breakpoint. Round 0 is scored by the base model."""
    budgets = sorted(int(b) for b in budgets if int(b) > 0)
    rng_pool = target_val.copy()
    labeled_idx = []
    cells = {}
    model, tok = load_base_model(base_model_path, device)  # round-0 scorer = base model
    owns_model = True
    prev = 0
    for B in budgets:
        need = B - prev
        remaining = rng_pool.drop(index=labeled_idx, errors='ignore')
        if need > 0 and len(remaining) > 0:
            if acq == 'random':
                scores = None
            elif acq == 'bald':
                scores = bald_scores(mc_dropout_p1(model, remaining, tok, device, mc_passes))
            else:
                p1 = predict_probs(model, remaining, tok, device)
                scores = acquisition_scores(acq, remaining, p1, model, tok, device, mc_passes)
            pick = select_gold(remaining, acq, scores, need, seed + B, label_balanced)
            labeled_idx.extend(list(pick))
        gold = target_val.loc[labeled_idx, ['data', 'label']]
        if owns_model:
            del model; torch.cuda.empty_cache(); owns_model = False
        if gold['label'].nunique() < 2:
            cells[B] = {'error': 'single class in gold', 'arm': acq, 'loop': 'iter', 'B': int(B)}
        else:
            t0 = time.time()
            # train the round model on the cumulative labeled set (from base each round)
            model, tok = train_bert(gold, base_model_path, device, seed)
            owns_model = True
            cells[B] = {**evaluate_model(model, tok, target_test, device),
                        'arm': acq, 'loop': 'iter', 'B': int(B),
                        'gold_n': int(len(labeled_idx)), 'elapsed_sec': time.time() - t0}
        prev = B
    if owns_model:
        del model; torch.cuda.empty_cache()
    return cells


# ---------------------------------------------------------------------------
# Self-training cell:  buy H random gold + pseudo-label by the target function
# ---------------------------------------------------------------------------
def run_ssl(target_val, target_test, base_model_path, device, target_fn, H, params, seed):
    if H >= len(target_val):                              # full gold; no pseudo needed
        train_df = target_val[['data', 'label']].copy()
        gold_n, pseudo_n, pseudo_acc = len(train_df), 0, None
    else:
        rng = np.random.default_rng(seed)
        gold_idx = (rng.choice(target_val.index.values, size=H, replace=False)
                    if H > 0 else np.array([], dtype=target_val.index.dtype))
        gold_set = set(gold_idx.tolist())
        gold = target_val.loc[gold_idx, ['data', 'label']]
        remaining = target_val.drop(index=list(gold_set), errors='ignore')
        pool_idx, pseudo_labels = pseudo_select(target_fn, remaining, params, H)
        if len(pool_idx) > 0:
            pseudo = target_val.loc[pool_idx, ['data', 'label']].copy()
            pseudo_acc = float((pseudo_labels.values == pseudo['label'].values).mean())
            pseudo['label'] = pseudo_labels.values
        else:
            pseudo = pd.DataFrame(columns=['data', 'label']); pseudo_acc = None
        train_df = pd.concat([gold, pseudo], ignore_index=True)
        gold_n, pseudo_n = len(gold), len(pseudo)
    if len(train_df) == 0:
        return {'error': 'empty train', 'arm': target_fn, 'H': int(H)}
    if train_df['label'].nunique() < 2:
        return {'error': 'single class', 'arm': target_fn, 'H': int(H),
                'gold_n': int(gold_n), 'pseudo_n': int(pseudo_n)}
    t0 = time.time()
    m = fit_eval(train_df, target_test, base_model_path, device, seed)
    return {**m, 'arm': target_fn, 'H': int(H), 'gold_n': int(gold_n),
            'pseudo_n': int(pseudo_n), 'pseudo_acc': pseudo_acc,
            'train_n': int(len(train_df)), 'elapsed_sec': time.time() - t0}


# ---------------------------------------------------------------------------
# Cell keys (deterministic per config -> enables skip-on-resume)
# ---------------------------------------------------------------------------
def al_key(loop, acq, B):
    return f'AL__{loop}__{acq}__B{int(B)}'


def ssl_key(target_fn, H, params):
    p = {'conf_threshold': f"tau{params['tau']}", 'entropy_threshold': f"c{params['entropy_cutoff']}",
         'margin_topk': f"k{params['topk']}", 'ratio_cap': f"r{params['ratio']}_tau{params['tau']}",
         'agreement': f"dtau{params['das_tau']}"}.get(target_fn, '')
    return f'SSL__{target_fn}__H{int(H)}__{p}'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def resolve_base_model(src):
    for bs in ('bs64', 'bs32'):
        p = f'models/source_bert/{src}/{src}_base_{bs}.pth'
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'no base model for {src} under models/source_bert/{src}/')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True, choices=['active', 'self'])
    ap.add_argument('--pair', required=True, help='src_to_tgt, e.g. davidson_to_hateval')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    ap.add_argument('--out-dir', default=DEFAULT_OUT)
    # active-learning args
    ap.add_argument('--acq', nargs='+', default=['random', 'uncertainty', 'bald'],
                    help=f'baseline:{ACQ_BASELINE}  treatment:{ACQ_DISAGREE}')
    ap.add_argument('--al-loop', choices=['static', 'iterative', 'both'], default='both')
    ap.add_argument('--budgets', type=int, nargs='+', default=[100, 200, 500, 1000])
    ap.add_argument('--score-with', choices=['precomputed', 'model'], default='precomputed',
                    help="static scoring source: 'precomputed'=source-BERT calibrated p1 "
                         "(matches prior experiments); 'model'=fresh base-model inference")
    ap.add_argument('--mc-passes', type=int, default=20, help='MC-dropout passes for BALD')
    ap.add_argument('--label-balanced', action='store_true',
                    help='class-balance the acquired batch (uses gold labels; oracle, disclosed)')
    # self-training args
    ap.add_argument('--ssl', nargs='+', default=['conf_threshold'],
                    help=f'baseline:{SSL_BASELINE}  treatment:{SSL_DISAGREE}')
    ap.add_argument('--Hs', type=int, nargs='+', default=[0, 200, 1000],
                    help='gold budget (random) layered under the pseudo-labels')
    ap.add_argument('--tau', type=float, default=0.9, help='BERT confidence floor (conf_threshold/ratio_cap)')
    ap.add_argument('--topk', type=int, default=1000, help='K for margin_topk')
    ap.add_argument('--entropy-cutoff', type=float, default=0.4, help='entropy ceiling (entropy_threshold)')
    ap.add_argument('--ratio', type=float, default=1.0, help='max pseudo:gold ratio (ratio_cap)')
    ap.add_argument('--das-tau', type=float, default=0.85, help='agreement (DAS) floor [treatment]')
    args = ap.parse_args()

    src, _, tgt = args.pair.partition('_to_')
    if not tgt:
        raise ValueError(f'--pair must be src_to_tgt, got {args.pair}')

    print(f"\n{'='*72}\nlearning_baselines · mode={args.mode} · {args.pair} · seeds={args.seeds}\n{'='*72}",
          flush=True)
    target_val, target_test = load_domain_pair_data(src, tgt)
    target_val = add_acq_features(target_val)
    target_test = add_acq_features(target_test)
    base_model_path = resolve_base_model(src)
    print(f"Base model: {base_model_path}", flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    params = {'tau': args.tau, 'topk': args.topk, 'entropy_cutoff': args.entropy_cutoff,
              'ratio': args.ratio, 'das_tau': args.das_tau}
    os.makedirs(args.out_dir, exist_ok=True)
    ran = 0
    for seed in args.seeds:
        payload = load_seed_payload(args.pair, seed, args.out_dir)
        payload.setdefault('runs', {})
        payload['mode'] = args.mode
        payload['target_val_n'] = int(len(target_val))

        if args.mode == 'active':
            loops = ['static', 'iterative'] if args.al_loop == 'both' else [args.al_loop]
            for acq in args.acq:
                # iterative is one call that yields a cell per budget breakpoint
                if 'iterative' in loops:
                    pending = [B for B in args.budgets
                               if al_key('iter', acq, B) not in payload['runs']
                               or 'auc' not in payload['runs'][al_key('iter', acq, B)]]
                    if pending:
                        print(f"\n[seed={seed}] AL iterative · {acq} · budgets={args.budgets}", flush=True)
                        try:
                            cells = run_al_iterative(target_val, target_test, base_model_path, device,
                                                     acq, args.budgets, seed, args.mc_passes,
                                                     args.label_balanced)
                        except Exception as e:
                            torch.cuda.empty_cache()
                            cells = {B: {'error': f'crash: {e}', 'arm': acq, 'loop': 'iter', 'B': int(B)}
                                     for B in args.budgets}
                        for B, cell in cells.items():
                            payload['runs'][al_key('iter', acq, B)] = cell
                            ran += 1
                        payload['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
                        save_seed_payload(args.pair, seed, payload, args.out_dir)
                if 'static' in loops:
                    for B in args.budgets:
                        key = al_key('static', acq, B)
                        if key in payload['runs'] and 'auc' in payload['runs'][key]:
                            continue
                        print(f"\n[seed={seed}] {key}", flush=True)
                        try:
                            cell = run_al_static(target_val, target_test, base_model_path, device,
                                                 acq, B, seed, args.score_with, args.mc_passes,
                                                 args.label_balanced)
                        except Exception as e:
                            torch.cuda.empty_cache()
                            cell = {'error': f'crash: {e}', 'arm': acq, 'loop': 'static', 'B': int(B)}
                        payload['runs'][key] = cell
                        payload['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
                        save_seed_payload(args.pair, seed, payload, args.out_dir)
                        ran += 1
                        _log_cell(cell)
        else:  # self-training
            for target_fn in args.ssl:
                for H in args.Hs:
                    key = ssl_key(target_fn, H, params)
                    if key in payload['runs'] and 'auc' in payload['runs'][key]:
                        continue
                    print(f"\n[seed={seed}] {key}", flush=True)
                    try:
                        cell = run_ssl(target_val, target_test, base_model_path, device,
                                       target_fn, H, params, seed)
                    except Exception as e:
                        torch.cuda.empty_cache()
                        cell = {'error': f'crash: {e}', 'arm': target_fn, 'H': int(H)}
                    payload['runs'][key] = cell
                    payload['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
                    save_seed_payload(args.pair, seed, payload, args.out_dir)
                    ran += 1
                    _log_cell(cell)

    print(f"\nDone. new cells written: {ran}  ->  {args.out_dir}/{args.pair}_s*.json")
    return 0


def _log_cell(cell):
    if 'auc' in cell:
        print(f"  AUC={cell['auc']:.4f}  minRecall={cell['minority_recall']:.4f}  "
              f"gold={cell.get('gold_n','-')}  pseudo={cell.get('pseudo_n','-')}  "
              f"pseudo_acc={cell.get('pseudo_acc','-')}", flush=True)
    else:
        print(f"  ERR: {cell.get('error')}", flush=True)


if __name__ == '__main__':
    sys.exit(main())
