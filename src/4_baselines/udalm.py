#!/usr/bin/env python3
"""
UDALM baseline -- Karouzos, Paraskevopoulos & Potamianos (2021), NAACL-HLT,
"UDALM: Unsupervised Domain Adaptation through Language Modeling".

WHY THIS METHOD
  Three independent literature reviews converged on UDALM as the highest value-per-hour
  addition after DAPT. It is purpose-built for exactly our setting (labeled source +
  unlabeled target, BERT encoder), it reports 91.74% on the 12 Amazon domain pairs
  (+1.11% absolute over the prior state of the art), and -- relevant to us -- the same
  paper reports that domain-ADVERSARIAL training performed WORSE than plain source-only
  BERT and needed heavy per-setting tuning. That is why we implement UDALM and cite the
  adversarial family as published failures rather than re-running it.

THE METHOD (two stages)
  Stage 1  DAPT: continued MLM on the unlabeled target pool.
  Stage 2  MIXED fine-tuning: ONE model, TWO heads on a SHARED encoder, trained jointly on
             L = lambda * L_CE(labeled source)  +  (1-lambda) * L_MLM(unlabeled target)
           Stage 2 is the paper's contribution: instead of MLM *then* task (which is DAPT),
           the MLM signal keeps flowing while the classifier learns, so the encoder cannot
           drift back to source-only features.

ZERO TARGET LABELS -- INCLUDING MODEL SELECTION
  This matters and we verified it. The paper's stopping criterion is the MIXED loss, which
  we reproduce as
        lambda * CE(held-out SOURCE dev)  +  (1-lambda) * MLM(held-out TARGET slice)
  The CE term uses SOURCE labels (allowed -- we have them) and the MLM term uses no labels
  at all. No target label is touched anywhere in this script, so it stays comparable to our
  zero-human-label arms. A baseline that tuned on target labels would not be.

COMPARABILITY
  Same encoder (bert-base-uncased, hidden_dropout_prob=0.3) and the same class-weighted CE
  as source_bert.train_bert / the M0 recipe. The optimizer schedule follows UDALM's
  own published settings (10 epochs, lr 1e-5) rather than M0's, because using the paper's
  recipe is what makes this a faithful baseline rather than a hobbled one.

  Ladder this completes:
    M0     : bert-base ------------------------------> CE(source)
    DAPT   : bert-base -> MLM(target) --------------->  CE(source)          [dapt_tapt.py]
    UDALM  : bert-base -> MLM(target) -> joint [ lam*CE(src) + (1-lam)*MLM(tgt) ] [this script]

HYPERPARAMETERS -- recovered verbatim from the paper, not guessed
    L(s,t) = lambda * L_CLF(s)  +  (1 - lambda) * L_MLM(t)          (their Eq. 2)
  with lambda set to the RATIO OF SOURCE SAMPLES IN THE MIXED BATCH, lambda = n/(n+m).
  Their setup: batch of 36 = one source sub-batch of 4 + eight target sub-batches of 4,
  i.e. n=4, m=32, lambda = 1/9. Stage 1 (DPT): batch 8, 3 epochs. Stage 2: 10 epochs,
  AdamW lr 1e-5, early stopping on the mixed loss itself.
  We reproduce all of these. Note lambda = 1/9 means the objective is MLM-dominated
  (8/9 of the weight) -- that is the paper's design, not an error.
  Reference implementation: https://github.com/ckarouzos/slp_daptmlm

USAGE
  LABELER=llama3raw python -u src/4_baselines/udalm.py --pair davidson_to_hateval --seeds 42 43 44
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, json, time, argparse, itertools
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from source_bert import predict_probs, calculate_das_scores  # noqa: E402
from data_loading import (  # noqa: E402
    load_and_merge_data, split_and_prepare_datasets)
from dapt_tapt import run_mlm, full_metrics, official_hateval_test  # noqa: E402
from transformers import (BertTokenizer, BertForMaskedLM, BertForSequenceClassification,  # noqa: E402
                          DataCollatorForLanguageModeling, get_scheduler)
from torch.optim import AdamW                              # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

DATASETS = ('davidson', 'hateval', 'hatexplain')
MAXLEN = 128        # max observed token length in these corpora is 122


class ClsData(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok([str(t) for t in texts], truncation=True, max_length=MAXLEN,
                       padding='max_length', return_tensors='pt')
        self.y = torch.tensor([int(v) for v in labels])

    def __len__(self):
        return self.y.size(0)

    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}
        d['labels'] = self.y[i]
        return d


class MlmData(Dataset):
    def __init__(self, texts, tok):
        self.enc = tok([str(t) for t in texts], truncation=True, max_length=MAXLEN,
                       padding='max_length', return_tensors='pt')

    def __len__(self):
        return self.enc['input_ids'].size(0)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()}


def build_shared(device, mlm_state=None):
    """One BertModel encoder shared by an MLM head and a classification head.

    Sharing direction matters: BertForMaskedLM builds its encoder with
    add_pooling_layer=False, but BertForSequenceClassification reads outputs[1] (the pooled
    output). So we keep the CLASSIFIER's encoder (which has a pooler) and point the MLM head
    at it -- not the other way round, which raises IndexError on the first forward pass.
    """
    mlm = BertForMaskedLM.from_pretrained('bert-base-uncased')
    clf = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    if mlm_state is not None:                       # start stage 2 from the stage-1 DAPT encoder
        clf.bert.load_state_dict(mlm_state, strict=False)
    mlm.bert = clf.bert                             # SHARE the encoder (same nn.Module object)
    return mlm.to(device), clf.to(device)


def udalm_stage2(clf, mlm, src_tr, src_dev, tgt_tr, tgt_dev, tok, device,
                 lam, epochs, lr, batch_cls, batch_mlm, seed):
    """Joint training: L = lam*CE(source) + (1-lam)*MLM(target). Selection by the MIXED loss."""
    torch.manual_seed(seed); np.random.seed(seed)
    coll = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15)

    dl_c = DataLoader(ClsData(src_tr['data'], src_tr['label'], tok),
                      batch_size=batch_cls, shuffle=True, drop_last=False)
    dl_m = DataLoader(MlmData(tgt_tr, tok), batch_size=batch_mlm, shuffle=True,
                      collate_fn=coll, drop_last=False)
    dl_cd = DataLoader(ClsData(src_dev['data'], src_dev['label'], tok),
                       batch_size=64, shuffle=False)
    dl_md = DataLoader(MlmData(tgt_dev, tok), batch_size=64, shuffle=False, collate_fn=coll)

    y = np.asarray(src_tr['label']).astype(int)
    if len(np.unique(y)) < 2:
        ce = torch.nn.CrossEntropyLoss()
    else:
        w = torch.tensor(compute_class_weight('balanced', classes=np.unique(y), y=y),
                         dtype=torch.float).to(device)
        ce = torch.nn.CrossEntropyLoss(weight=w)      # same class weighting as train_bert

    params = list({id(p): p for p in itertools.chain(clf.parameters(), mlm.parameters())}.values())
    opt = AdamW(params, lr=lr, weight_decay=0.01)
    steps = max(len(dl_c), 1) * epochs
    sched = get_scheduler('linear', optimizer=opt, num_warmup_steps=int(0.1 * steps),
                          num_training_steps=steps)

    def mixed_dev_loss():
        clf.eval(); mlm.eval(); tc = nc = tm = nm = 0.0
        with torch.no_grad():
            for b in dl_cd:
                lab = b.pop('labels').to(device)
                b = {k: v.to(device) for k, v in b.items()}
                tc += ce(clf(**b).logits, lab).item() * lab.size(0); nc += lab.size(0)
            for b in dl_md:
                b = {k: v.to(device) for k, v in b.items()}
                tm += mlm(**b).loss.item() * b['input_ids'].size(0); nm += b['input_ids'].size(0)
        clf.train(); mlm.train()
        return lam * (tc / max(nc, 1)) + (1.0 - lam) * (tm / max(nm, 1))

    best = {'epoch': 0, 'loss': mixed_dev_loss(), 'state': None}
    hist = [{'epoch': 0, 'mixed_dev_loss': best['loss']}]
    print(f'      stage2 epoch 0: mixed_dev_loss={best["loss"]:.4f}', flush=True)

    clf.train(); mlm.train()
    for ep in range(1, epochs + 1):
        t0 = time.time(); it_m = iter(dl_m)
        for bc in dl_c:
            try:
                bm = next(it_m)
            except StopIteration:
                it_m = iter(dl_m); bm = next(it_m)
            lab = bc.pop('labels').to(device)
            bc = {k: v.to(device) for k, v in bc.items()}
            bm = {k: v.to(device) for k, v in bm.items()}
            opt.zero_grad()
            loss = lam * ce(clf(**bc).logits, lab) + (1.0 - lam) * mlm(**bm).loss
            loss.backward(); opt.step(); sched.step()
        dl = mixed_dev_loss()
        hist.append({'epoch': ep, 'mixed_dev_loss': dl, 'sec': round(time.time() - t0, 1)})
        print(f'      stage2 epoch {ep}: mixed_dev_loss={dl:.4f} ({time.time()-t0:.0f}s)',
              flush=True)
        if dl < best['loss']:
            best = {'epoch': ep, 'loss': dl,
                    'state': {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}}

    if best['state'] is not None:
        clf.load_state_dict(best['state'])
    clf.eval()
    return best['epoch'], hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--lam', type=float, default=None,
                    help='paper: lambda = n/(n+m) from the mixed batch; computed if omitted')
    ap.add_argument('--mlm-epochs', type=int, nargs='+', default=[3],   # paper DPT: 3 epochs
                    help='stage-1 DAPT grid, selected by unsupervised MLM val loss')
    ap.add_argument('--epochs', type=int, default=10, help='stage-2 joint epochs (paper: 10)')
    ap.add_argument('--lr', type=float, default=1e-5)   # paper: AdamW 1e-5
    ap.add_argument('--batch-cls', type=int, default=4)    # paper: n=4 source per mixed batch
    ap.add_argument('--batch-mlm', type=int, default=32)   # paper: m=32 target per mixed batch
    ap.add_argument('--out-dir', default='results/baselines/udalm')
    args = ap.parse_args()

    if args.lam is None:
        args.lam = args.batch_cls / float(args.batch_cls + args.batch_mlm)
    src, tgt = args.pair.split('_to_')
    assert src in DATASETS and tgt in DATASETS
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = BertTokenizer.from_pretrained('bert-base-uncased')

    s_train, _, _ = split_and_prepare_datasets(load_and_merge_data(dataset=src))
    _, pool, test = split_and_prepare_datasets(load_and_merge_data(dataset=tgt))
    test = calculate_das_scores(test)
    off = official_hateval_test() if tgt == 'hateval' else None
    print(f'[{args.pair}] device={device} src_train={len(s_train)} pool={len(pool)} '
          f'test={len(test)} lam={args.lam}', flush=True)

    per_seed = {}
    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'udalm_{args.pair}_s{seed}.json')
        if os.path.exists(out_f):
            per_seed[seed] = json.load(open(out_f)); print(f'  seed {seed}: cached', flush=True)
            continue

        rng = np.random.default_rng(seed)
        # source dev (labels allowed) for the CE half of the stopping criterion
        si = rng.permutation(len(s_train)); ncut = max(100, int(0.1 * len(s_train)))
        s_dev = s_train.iloc[si[:ncut]]; s_tr = s_train.iloc[si[ncut:]]
        # target slice (NO labels used) for the MLM half
        pt = pool['data'].tolist(); ti = rng.permutation(len(pt))
        mcut = max(50, int(0.1 * len(pt)))
        t_dev = [pt[i] for i in ti[:mcut]]; t_tr = [pt[i] for i in ti[mcut:]]

        print(f'  seed {seed}: stage 1 (DAPT MLM on unlabeled pool) ...', flush=True)
        t0 = time.time()
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, 's1.pth')
            best_ep, mlm_hist = run_mlm(pt, sorted(set(args.mlm_epochs)), seed, device,
                                        5e-5, 8, ck)   # paper DPT: batch 8
            sd = torch.load(ck, map_location='cpu')
            enc = {k[len('bert.'):]: v for k, v in sd.items() if k.startswith('bert.')}
        s1 = time.time() - t0

        print(f'  seed {seed}: stage 2 (joint CE + {args.lam}*MLM) ...', flush=True)
        t1 = time.time()
        mlm_m, clf = build_shared(device, mlm_state=enc)
        ep2, hist2 = udalm_stage2(clf, mlm_m, s_tr, s_dev, t_tr, t_dev, tok, device,
                                  args.lam, args.epochs, args.lr,
                                  args.batch_cls, args.batch_mlm, seed)
        s2 = time.time() - t1

        r = {'pair': args.pair, 'seed': seed, 'method': 'UDALM (DAPT + mixed CE/MLM)',
             'lam': args.lam, 'stage1_mlm_epoch': best_ep, 'stage1_hist': mlm_hist,
             'stage2_epoch': ep2, 'stage2_hist': hist2,
             'stage1_sec': round(s1, 1), 'stage2_sec': round(s2, 1),
             'our_split': full_metrics(test['label'].values,
                                       predict_probs(clf, test, tok, device))}
        if off is not None:
            r['official_split'] = full_metrics(off['label'].values,
                                               predict_probs(clf, off, tok, device))
        del clf, mlm_m
        if device == 'cuda':
            torch.cuda.empty_cache()
        json.dump(r, open(out_f, 'w'), indent=2)
        per_seed[seed] = r
        msg = (f"    AUC={r['our_split']['auc']:.4f} "
               f"macroF1={r['our_split']['macro_f1']*100:.1f}")
        if off is not None:
            msg += (f" | OFFICIAL AUC={r['official_split']['auc']:.4f} "
                    f"macroF1={r['official_split']['macro_f1']*100:.1f}")
        print(msg + f'  (s1 {s1:.0f}s + s2 {s2:.0f}s)', flush=True)

    good = list(per_seed.values())

    def agg(split, key):
        v = [r[split][key] for r in good if split in r]
        return (float(np.mean(v)), float(np.std(v))) if v else (float('nan'), float('nan'))

    summary = {'pair': args.pair, 'method': 'UDALM', 'lam': args.lam, 'n_seeds': len(good),
               'our_split': {k: agg('our_split', k)
                             for k in ('auc', 'macro_f1', 'minority_recall')}}
    if off is not None:
        summary['official_split'] = {k: agg('official_split', k)
                                     for k in ('auc', 'macro_f1', 'minority_recall')}
    json.dump(summary, open(os.path.join(args.out_dir, f'SUMMARY_{args.pair}.json'), 'w'),
              indent=2)

    print('\n' + '=' * 78)
    print(f'{args.pair}  UDALM (Karouzos et al. 2021)  n_seeds={len(good)}  lambda={args.lam}')
    m, s = agg('our_split', 'auc'); f, fs = agg('our_split', 'macro_f1')
    print(f'  our split      : AUC {m:.4f}+-{s:.4f}   macroF1 {f*100:.1f}+-{fs*100:.1f}')
    if off is not None:
        m, s = agg('official_split', 'auc'); f, fs = agg('official_split', 'macro_f1')
        print(f'  OFFICIAL HatEval: AUC {m:.4f}+-{s:.4f}   macroF1 {f*100:.1f}+-{fs*100:.1f}')
        print('  (published, zero human labels: Bose no-adapt 51.3, best UDA 51.4, Antypas 55.0)')
    print('=' * 78)


if __name__ == '__main__':
    main()
