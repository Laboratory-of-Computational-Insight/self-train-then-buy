#!/usr/bin/env python3
"""
DAPT / TAPT baseline: continued masked-language-model pretraining on the UNLABELED target pool,
then supervised fine-tuning on the labeled source split.

WHY THIS METHOD
  Continued pretraining is the single most-cited domain-adaptation family in NLP
  (Gururangan et al., 2020, "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks",
  ACL) and it is the ONE family that has been shown to actually work on this dataset family:
  Bose et al. (2021, SocialNLP) found that PBLM, PERL, HATN and AAD all UNDERPERFORM plain
  no-adaptation transfer, while MLM-fine-tuning on the unlabeled target corpus was their best
  method. Bose et al. (2022, Findings ACL) reconfirmed it. Our paper currently has no
  continued-pretraining arm, so this is the missing standard baseline.

  Because our target pool is the task corpus itself, this is closest to Gururangan et al.'s
  TAPT (task-adaptive pretraining); we report it as DAPT/TAPT and say so.

THE ABLATION IS CLEAN
  M0   : bert-base-uncased ---------------------> train_bert(source) -> eval(target test)
  DAPT : bert-base-uncased -> MLM(target pool) -> train_bert(source) -> eval(target test)
  The supervised stage is byte-identical (source_bert.train_bert, the same function and
  hyperparameters that produced M0: 3 epochs, AdamW lr 2e-5 wd 0.01, class-weighted CE,
  linear schedule + 10% warmup, batch 64, max_len 512). The ONLY difference is the MLM step.

ZERO TARGET LABELS -- INCLUDING FOR MODEL SELECTION
  MLM needs no labels. We hold out 10% of the pool as an MLM validation slice and keep the
  epoch with the lowest *MLM* validation loss. That criterion is fully unsupervised, so no
  target label touches this baseline at any point. This matters: a baseline that peeked at
  target labels would not be comparable to our zero-label arms.

FAIRNESS
  We sweep MLM epochs (default 3/10/30) and select by unsupervised MLM validation loss, so the
  baseline is reported at its best faith rather than under-trained. Under-training a baseline
  and then beating it is exactly the failure mode this script is designed to avoid.

USAGE
  LABELER=llama3raw python -u src/4_baselines/dapt_tapt.py --pair davidson_to_hateval --seeds 42 43 44
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, json, time, math, argparse, tempfile
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from source_bert import (            # noqa: E402
    train_bert, predict_probs, resolve_base_model)
from data_loading import (  # noqa: E402
    load_and_merge_data, split_and_prepare_datasets)
from source_bert import calculate_das_scores  # noqa: E402
from transformers import (BertTokenizer, BertForMaskedLM, BertForSequenceClassification,  # noqa: E402
                          DataCollatorForLanguageModeling, get_scheduler)
from torch.optim import AdamW                            # noqa: E402
from sklearn.metrics import roc_auc_score, f1_score, recall_score  # noqa: E402

SIG = 'data/full/signals'
DATASETS = ('davidson', 'hateval', 'hatexplain')
VOTE_COLS = [f'prob_Q{i}_1' for i in range(1, 11)]


class MLMTexts(Dataset):
    def __init__(self, texts, tok, max_len=128):
        # 128 is ample: max observed token length in these corpora is 122.
        self.enc = tok([str(t) for t in texts], truncation=True, max_length=max_len,
                       padding='max_length', return_tensors='pt')

    def __len__(self):
        return self.enc['input_ids'].size(0)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()}


def full_metrics(y, p):
    y = np.asarray(y).astype(int)
    yhat = (p >= 0.5).astype(int)
    minority = int(np.argmin(np.bincount(y, minlength=2)))
    return {'auc': float(roc_auc_score(y, p)),
            'macro_f1': float(f1_score(y, yhat, average='macro')),
            'minority_recall': float(recall_score(y, yhat, pos_label=minority)),
            'n': int(len(y))}


def source_train_split(src):
    """The exact source split M0 was trained on (train_source_bert.py uses split_and_prepare_datasets[0])."""
    train, _, _ = split_and_prepare_datasets(load_and_merge_data(dataset=src))
    return train


def target_pool_and_test(tgt):
    _, val, test = split_and_prepare_datasets(load_and_merge_data(dataset=tgt))
    return calculate_das_scores(val), calculate_das_scores(test)


def official_hateval_test():
    d = pd.read_csv(f'{SIG}/log_2_llama3raw_hateval_labeled.csv', low_memory=False)
    return d[d['split'] == 'test'].copy().reset_index(drop=True)


def run_mlm(pool_texts, epochs_grid, seed, device, lr, batch_size, out_state):
    """Continued MLM pretraining on the unlabeled pool.

    Returns (best_epoch, history). Selection is by MLM validation loss -> NO LABELS USED.
    Writes the best encoder's bert.* weights merged into a BertForSequenceClassification
    state_dict at `out_state`, so source_bert.train_bert can consume it unchanged.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    tok = BertTokenizer.from_pretrained('bert-base-uncased')

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool_texts))
    n_val = max(50, int(0.10 * len(pool_texts)))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    tr = MLMTexts([pool_texts[i] for i in tr_idx], tok)
    va = MLMTexts([pool_texts[i] for i in val_idx], tok)

    coll = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15)
    dl_tr = DataLoader(tr, batch_size=batch_size, shuffle=True, collate_fn=coll)
    dl_va = DataLoader(va, batch_size=batch_size, shuffle=False, collate_fn=coll)

    model = BertForMaskedLM.from_pretrained('bert-base-uncased').to(device)
    max_ep = max(epochs_grid)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    nsteps = len(dl_tr) * max_ep
    sched = get_scheduler('linear', optimizer=opt,
                          num_warmup_steps=int(0.1 * nsteps), num_training_steps=nsteps)

    def val_loss():
        model.eval(); tot = n = 0
        with torch.no_grad():
            for b in dl_va:
                b = {k: v.to(device) for k, v in b.items()}
                tot += model(**b).loss.item() * b['input_ids'].size(0)
                n += b['input_ids'].size(0)
        model.train()
        return tot / max(n, 1)

    history, best = [], {'epoch': 0, 'val_loss': val_loss(), 'state': None}
    history.append({'epoch': 0, 'val_mlm_loss': best['val_loss']})
    print(f'      MLM epoch 0 (no adaptation): val_loss={best["val_loss"]:.4f}', flush=True)

    model.train()
    for ep in range(1, max_ep + 1):
        t0 = time.time()
        for b in dl_tr:
            b = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            model(**b).loss.backward()
            opt.step(); sched.step()
        if ep in epochs_grid:
            vl = val_loss()
            history.append({'epoch': ep, 'val_mlm_loss': vl, 'sec': round(time.time() - t0, 1)})
            print(f'      MLM epoch {ep}: val_loss={vl:.4f} ({time.time()-t0:.0f}s)', flush=True)
            if vl < best['val_loss']:
                best = {'epoch': ep, 'val_loss': vl,
                        'state': {k: v.detach().cpu().clone()
                                  for k, v in model.bert.state_dict().items()}}

    # merge the selected encoder into a sequence-classification state_dict for train_bert
    clf = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    if best['state'] is not None:
        missing, unexpected = clf.bert.load_state_dict(best['state'], strict=False)
        if unexpected:
            print(f'      [warn] unexpected MLM keys ignored: {list(unexpected)[:4]}', flush=True)
    torch.save(clf.state_dict(), out_state)
    del model, clf
    if device == 'cuda':
        torch.cuda.empty_cache()
    return best['epoch'], history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--mlm-epochs', type=int, nargs='+', default=[3, 10, 30],
                    help='grid; selected by UNSUPERVISED MLM validation loss')
    ap.add_argument('--mlm-lr', type=float, default=5e-5)
    ap.add_argument('--mlm-batch', type=int, default=32)
    ap.add_argument('--out-dir', default='results/baselines/dapt_tapt')
    args = ap.parse_args()

    src, tgt = args.pair.split('_to_')
    assert src in DATASETS and tgt in DATASETS
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    s_train = source_train_split(src)
    pool, test = target_pool_and_test(tgt)
    off = official_hateval_test() if tgt == 'hateval' else None
    print(f'[{args.pair}] device={device} source_train={len(s_train)} pool={len(pool)} '
          f'test={len(test)}' + (f' official={len(off)}' if off is not None else ''), flush=True)

    per_seed = {}
    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'dapt_{args.pair}_s{seed}.json')
        if os.path.exists(out_f):
            per_seed[seed] = json.load(open(out_f)); print(f'  seed {seed}: cached', flush=True)
            continue
        print(f'  seed {seed}: MLM on unlabeled pool ...', flush=True)
        t0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, 'dapt_init.pth')
            best_ep, hist = run_mlm(pool['data'].tolist(), sorted(set(args.mlm_epochs)),
                                    seed, device, args.mlm_lr, args.mlm_batch, ck)
            mlm_s = time.time() - t0
            print(f'    selected MLM epoch={best_ep} (unsupervised); supervised FT on source ...',
                  flush=True)
            t1 = time.time()
            M, tok = train_bert(s_train[['data', 'label']].copy(), ck, device, seed)
        ft_s = time.time() - t1

        r = {'pair': args.pair, 'seed': seed, 'method': 'DAPT/TAPT (MLM-on-target + source FT)',
             'mlm_selected_epoch': best_ep, 'mlm_history': hist,
             'mlm_sec': round(mlm_s, 1), 'ft_sec': round(ft_s, 1),
             'n_source_train': int(len(s_train)), 'n_pool': int(len(pool)),
             'our_split': full_metrics(test['label'].values,
                                       predict_probs(M, test, tok, device))}
        if off is not None:
            r['official_split'] = full_metrics(off['label'].values,
                                               predict_probs(M, off, tok, device))
        del M
        if device == 'cuda':
            torch.cuda.empty_cache()
        json.dump(r, open(out_f, 'w'), indent=2)
        per_seed[seed] = r
        msg = f"    AUC={r['our_split']['auc']:.4f} macroF1={r['our_split']['macro_f1']*100:.1f}"
        if off is not None:
            msg += (f" | OFFICIAL AUC={r['official_split']['auc']:.4f} "
                    f"macroF1={r['official_split']['macro_f1']*100:.1f}")
        print(msg + f"  (mlm {mlm_s:.0f}s + ft {ft_s:.0f}s)", flush=True)

    good = list(per_seed.values())

    def agg(split, key):
        v = [r[split][key] for r in good if split in r]
        return (float(np.mean(v)), float(np.std(v))) if v else (float('nan'), float('nan'))

    summary = {'pair': args.pair, 'method': 'DAPT/TAPT', 'n_seeds': len(good),
               'mlm_epochs_selected': [r['mlm_selected_epoch'] for r in good],
               'our_split': {k: agg('our_split', k)
                             for k in ('auc', 'macro_f1', 'minority_recall')}}
    if off is not None:
        summary['official_split'] = {k: agg('official_split', k)
                                     for k in ('auc', 'macro_f1', 'minority_recall')}
    json.dump(summary, open(os.path.join(args.out_dir, f'SUMMARY_{args.pair}.json'), 'w'), indent=2)

    print('\n' + '=' * 78)
    print(f'{args.pair}  DAPT/TAPT (continued MLM on unlabeled target, then source FT)')
    print(f'  n_seeds={len(good)}  MLM epochs selected (unsupervised): '
          f'{[r["mlm_selected_epoch"] for r in good]}')
    m, s = agg('our_split', 'auc'); f, fs = agg('our_split', 'macro_f1')
    print(f'  our split      : AUC {m:.4f}+-{s:.4f}   macroF1 {f*100:.1f}+-{fs*100:.1f}')
    if off is not None:
        m, s = agg('official_split', 'auc'); f, fs = agg('official_split', 'macro_f1')
        print(f'  OFFICIAL HatEval: AUC {m:.4f}+-{s:.4f}   macroF1 {f*100:.1f}+-{fs*100:.1f}')
        print('  (published on this test set, zero human labels: Bose no-adapt 51.3, '
              'best UDA 51.4, Antypas 55.0)')
    print('=' * 78)


if __name__ == '__main__':
    main()
