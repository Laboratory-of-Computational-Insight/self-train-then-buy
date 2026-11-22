#!/usr/bin/env python3
"""
CLASSIC TRI-TRAINING baseline -- Zhou & Li (2005), as re-evaluated by
Ruder & Plank, ACL 2018, "Strong Baselines for Neural Semi-supervised Learning under Domain Shift".

WHY THIS METHOD, FOR THIS PAPER SPECIFICALLY
  Tri-training is an AGREEMENT-based bootstrapping rule over an unlabeled target pool: an
  example is pseudo-labeled for model i exactly when the other two models AGREE on it. That is
  structurally the same idea as this paper's agreement arms (jsd_agree / the DAS-agreement
  filter), which makes it the natural prior-work foil for our whole agreement/disagreement
  framework -- far more informative than beating an adversarial method.
  It is also ACL 2018 with 178 citations whose explicit thesis is that "classic tri-training
  outperforms task-agnostic state-of-the-art semi-supervised learning and recent neural
  adaptation approaches", i.e. the same rhetorical shape as Bose's negative results and ours.
  A reviewer cannot dismiss it as a strawman, and it is NOT one of the PBLM/PERL/HATN/AAD
  methods Bose already published as failures on this dataset family.

ALGORITHM (Algorithm 2 of the paper, reproduced exactly)
  1. Draw 3 bootstrap samples of the labeled SOURCE set (with replacement, same size as L).
  2. Train m1, m2, m3 -- each from bert-base-uncased, NOT from M0 (see DIVERSITY below).
  3. Repeat R rounds:
       for i in 1..3:  L_i = { (x, p_j(x)) : x in U, p_j(x) == p_k(x) },  j,k != i
       for i in 1..3:  m_i <- train one warm-start epoch on  L  U  L_i
     Pseudo-labels are NOT accumulated across rounds -- L_i is rebuilt from scratch each round
     (Zhou & Li: "unlabeled examples labeled in the (t-1)th round won't be put into the
     original labeled example set"). Confirmed in the released code.
  4. Predict by majority vote; for AUC use the mean of the three softmax P(hate).

FAITHFULNESS NOTES (all verified against the paper + released code)
  * Hard argmax agreement, NO confidence threshold. The paper: "We did not find this to
    outperform prediction without threshold for traditional tri-training."
  * One warm-start epoch per round (released code: model.fit(..., 1, ...) on the live model),
    not a 3-epoch retrain. 3 epochs only for the round-0 base models.
  * Candidate pool: the paper samples 10k unlabeled candidates per round; our |U| is
    2,671-5,000 < 10k so we use ALL of U, which is what their own sentiment setting did.
  * We run PLAIN tri-training only, not tri-training-with-disagreement (the paper measured
    the disagreement variant as worse).

ZERO TARGET LABELS. Pseudo-labels come only from source-trained model agreement. Target gold
is used for the final metric and nothing else -- no thresholding, no model selection, no
early stopping on target.

TWO CONTROLS THIS SCRIPT ADDS THAT THE ORIGINAL PAPER DOES NOT
  (1) ENSEMBLE CONTROL. Tri-training uses three models, so part of any gain is plain
      ensembling rather than adaptation. The paper's baseline is a SINGLE model, so it never
      separates the two. We report round 0 -- the 3-model source-only ensemble -- so the
      adaptation effect is isolated. Without this the comparison would be unfair to our own
      single-model arms.
  (2) DIVERSITY DIAGNOSTIC. Ruder & Plank's base models were 50-unit MLPs over tf-idf, which
      bootstrap resampling genuinely diversifies. Three BERT fine-tunes from the same
      checkpoint on ~63%-overlapping samples are far more correlated, and if they agree on
      almost everything the method silently degenerates into ensemble self-training. We log
      pairwise agreement every round so the mechanism is auditable rather than assumed.

USAGE
  LABELER=llama3raw python -u src/4_baselines/tri_training.py --pair davidson_to_hateval --seeds 42 43 44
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
from dapt_tapt import full_metrics, official_hateval_test  # noqa: E402
from transformers import BertForSequenceClassification    # noqa: E402

DATASETS = ('davidson', 'hateval', 'hatexplain')


def fresh_bert_state(path):
    m = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    torch.save(m.state_dict(), path)
    del m


# --------------------------------------------------------------------------------------
# Local epoch-configurable clone of source_bert.train_bert.
#
# WHY IT EXISTS: the shared train_bert hardcodes epochs=3, but the released tri-training
# code trains ONE warm-start epoch per round (`model.fit(train_X, train_Y, 1, ...)` on the
# live model). Using 3 would be both unfaithful and 3x the GPU cost. We do NOT edit the
# shared harness -- other experiments depend on its exact behaviour -- so we mirror it here
# with epochs exposed. Every other hyperparameter is byte-identical to the shared version:
# bert-base-uncased, hidden_dropout_prob=0.3, class-weighted CE recomputed on the passed
# dataframe, AdamW lr 2e-5 wd 0.01, linear schedule with 10% warmup, batch 64, shuffle.
#
# max_len: we pass 128 rather than the harness default 512. Max observed token length in
# these corpora is 122, and with padding='max_length' the attention mask zeroes every pad
# position, so 128 and 512 give numerically identical logits (measured max |delta| in
# P(hate) = 1.9e-07 earlier this session). It is a ~3x speedup, not a change in results.
# --------------------------------------------------------------------------------------
def train_bert_epochs(train_df, base_model_path, device, seed, epochs,
                      max_len=128, batch_size=64):
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import BertTokenizer, get_scheduler
    from sklearn.utils.class_weight import compute_class_weight
    from bert_training import TextDataset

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
    else:                       # recomputed on L u L_i every round -- see (a) in the notes
        cw = torch.tensor(compute_class_weight('balanced', classes=np.unique(labels), y=labels),
                          dtype=torch.float).to(device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    opt = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    nsteps = len(dl) * epochs
    sched = get_scheduler('linear', optimizer=opt, num_warmup_steps=int(0.1 * nsteps),
                          num_training_steps=nsteps)
    model.train()
    for _ in range(epochs):
        for b in dl:
            opt.zero_grad()
            logits = model(input_ids=b['input_ids'].to(device),
                           attention_mask=b['attention_mask'].to(device)).logits
            loss_fn(logits, b['label'].to(device)).backward()
            opt.step(); sched.step()
    model.eval()
    return model, tokenizer


def save_state(model, path):
    torch.save(model.state_dict(), path)


def ensemble(models_toks, df, device):
    """Mean softmax P(hate) across the three models (the AUC score) + hard majority label."""
    P = np.stack([predict_probs(m, df, t, device) for m, t in models_toks])
    mean_p = P.mean(axis=0)
    votes = (P >= 0.5).astype(int).sum(axis=0)          # 0..3
    majority = (votes >= 2).astype(int)
    return mean_p, majority


def metrics_from_ensemble(y, mean_p, majority):
    from sklearn.metrics import roc_auc_score, f1_score, recall_score
    y = np.asarray(y).astype(int)
    minority = int(np.argmin(np.bincount(y, minlength=2)))
    return {'auc': float(roc_auc_score(y, mean_p)),
            'macro_f1': float(f1_score(y, majority, average='macro')),
            'minority_recall': float(recall_score(y, majority, pos_label=minority)),
            'n': int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--out-dir', default='results/baselines/tri_training')
    ap.add_argument('--smoke', action='store_true',
                    help='tiny subset, 1 seed, 1 round -- verifies the code path inside a real '
                         'SLURM allocation. Results are meaningless and are NOT written to disk.')
    args = ap.parse_args()

    src, tgt = args.pair.split('_to_')
    assert src in DATASETS and tgt in DATASETS
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    s_train, _, _ = split_and_prepare_datasets(load_and_merge_data(dataset=src))
    s_train = s_train[['data', 'label']].reset_index(drop=True)
    _, pool, test = split_and_prepare_datasets(load_and_merge_data(dataset=tgt))
    test = calculate_das_scores(test)
    off = official_hateval_test() if tgt == 'hateval' else None
    U = pool[['data', 'label']].reset_index(drop=True)   # labels held out, used for diagnostics only
    if args.smoke:
        s_train = s_train.head(200).reset_index(drop=True)
        U = U.head(150).reset_index(drop=True)
        test = test.head(120)
        off = off.head(120) if off is not None else None
        args.seeds, args.rounds = args.seeds[:1], 1
        print('*** SMOKE MODE: tiny subset, 1 seed, 1 round, nothing saved ***', flush=True)
    print(f'[{args.pair}] device={device} source={len(s_train)} pool={len(U)} test={len(test)}',
          flush=True)

    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'tritrain_{args.pair}_s{seed}.json')
        if args.smoke:
            out_f = os.path.join(tempfile.gettempdir(), f'smoke_{args.pair}_s{seed}.json')
        elif os.path.exists(out_f):
            print(f'  seed {seed}: cached', flush=True); continue

        rng = np.random.default_rng(seed)
        rec = {'pair': args.pair, 'seed': seed, 'rounds': args.rounds,
               'method': 'classic tri-training (Zhou & Li 2005; Ruder & Plank ACL 2018)',
               'n_source': int(len(s_train)), 'n_pool': int(len(U)), 'diagnostics': []}
        t_all = time.time()

        with tempfile.TemporaryDirectory() as td:
            init = os.path.join(td, 'init.pth'); fresh_bert_state(init)
            ckpts = [os.path.join(td, f'm{i}.pth') for i in range(3)]

            # ---- round 0: three bootstrap models, each from bert-base-uncased ----
            print(f'  seed {seed}: training 3 bootstrap base models ...', flush=True)
            models = []
            for i in range(3):
                idx = rng.choice(len(s_train), size=len(s_train), replace=True)   # n-out-of-n
                t0 = time.time()
                M, tok = train_bert_epochs(s_train.iloc[idx].reset_index(drop=True),
                                          init, device, seed * 10 + i, epochs=3)
                save_state(M, ckpts[i]); models.append((M, tok))
                print(f'    m{i}: {time.time()-t0:.0f}s  (unique rows {len(set(idx))}/{len(s_train)})',
                      flush=True)

            # ---- ENSEMBLE CONTROL: 3-model source-only, before any adaptation ----
            mp, mj = ensemble(models, test, device)
            rec['round0_ensemble'] = {'our_split': metrics_from_ensemble(test['label'].values, mp, mj)}
            if off is not None:
                mp0, mj0 = ensemble(models, off, device)
                rec['round0_ensemble']['official_split'] = metrics_from_ensemble(
                    off['label'].values, mp0, mj0)
            print(f"    [control] round-0 3-model ensemble: "
                  f"AUC={rec['round0_ensemble']['our_split']['auc']:.4f} "
                  f"macroF1={rec['round0_ensemble']['our_split']['macro_f1']*100:.1f}", flush=True)

            # ---- tri-training rounds ----
            for r in range(1, args.rounds + 1):
                Pu = np.stack([predict_probs(m, U, t, device) for m, t in models])
                yh = (Pu >= 0.5).astype(int)                       # hard argmax, no threshold
                # DIAGNOSTIC: pairwise agreement -> is there any diversity left?
                pw = [float((yh[a] == yh[b]).mean()) for a, b in ((0, 1), (0, 2), (1, 2))]
                diag = {'round': r, 'pairwise_agreement': [round(x, 4) for x in pw],
                        'all_three_agree': float((yh.std(axis=0) == 0).mean())}

                # MEMORY: the old models are needed only for Pu/yh, which are already
                # computed. Free them BEFORE training the replacements, otherwise peak
                # residency is old(3) + new(3) + in-training(1) = 7 BERT models, which
                # OOM-kills on a constrained node and needlessly risks the GPU run.
                for M, _ in models:
                    del M
                models = []
                if device == 'cuda':
                    torch.cuda.empty_cache()

                new_models = []
                for i in range(3):
                    j, k = [x for x in range(3) if x != i]
                    mask = (yh[j] == yh[k])
                    Li = pd.DataFrame({'data': U['data'].values[mask],
                                       'label': yh[j][mask]})
                    # pseudo-label quality (diagnostic only; target gold never used for training)
                    if mask.sum() > 0:
                        acc = float((yh[j][mask] == U['label'].values[mask]).mean())
                        pos = float((yh[j][mask] == 1).mean())
                    else:
                        acc = pos = float('nan')
                    diag[f'm{i}_n_pseudo'] = int(mask.sum())
                    diag[f'm{i}_pseudo_acc'] = acc
                    diag[f'm{i}_pseudo_pos_rate'] = pos
                    # train on L U L_i -- FULL source set, not the bootstrap sample.
                    # class weights are recomputed inside train_bert on this union, which is
                    # essential: agreement fires on easy majority-class rows, so stale source
                    # weights would quietly sink minority recall.
                    train_df = pd.concat([s_train, Li], ignore_index=True) if len(Li) else s_train
                    M, tok = train_bert_epochs(train_df, ckpts[i], device,
                                               seed * 10 + i, epochs=1)  # warm start from m_i
                    save_state(M, ckpts[i]); new_models.append((M, tok))
                models = new_models
                if device == 'cuda':
                    torch.cuda.empty_cache()
                rec['diagnostics'].append(diag)
                print(f"    round {r}: pairwise agree={diag['pairwise_agreement']} "
                      f"all3={diag['all_three_agree']:.3f} "
                      f"n_pseudo~{diag['m0_n_pseudo']} pseudo_acc~{diag['m0_pseudo_acc']:.3f}",
                      flush=True)

            # ---- final ----
            mp, mj = ensemble(models, test, device)
            rec['our_split'] = metrics_from_ensemble(test['label'].values, mp, mj)
            if off is not None:
                mp2, mj2 = ensemble(models, off, device)
                rec['official_split'] = metrics_from_ensemble(off['label'].values, mp2, mj2)
            for M, _ in models:
                del M
            if device == 'cuda':
                torch.cuda.empty_cache()

        rec['total_sec'] = round(time.time() - t_all, 1)
        json.dump(rec, open(out_f, 'w'), indent=2)
        msg = (f"    FINAL AUC={rec['our_split']['auc']:.4f} "
               f"macroF1={rec['our_split']['macro_f1']*100:.1f}")
        if off is not None:
            msg += (f" | OFFICIAL AUC={rec['official_split']['auc']:.4f} "
                    f"macroF1={rec['official_split']['macro_f1']*100:.1f}")
        print(msg + f"  ({rec['total_sec']}s)", flush=True)

    # ---- summary ----
    recs = [json.load(open(os.path.join(args.out_dir, f'tritrain_{args.pair}_s{s}.json')))
            for s in args.seeds
            if os.path.exists(os.path.join(args.out_dir, f'tritrain_{args.pair}_s{s}.json'))]
    if not recs:
        return

    def agg(path, key):
        v = []
        for r in recs:
            node = r
            for p in path:
                node = node.get(p, {}) if isinstance(node, dict) else {}
            if key in node:
                v.append(node[key])
        return (float(np.mean(v)), float(np.std(v))) if v else (float('nan'), float('nan'))

    summary = {'pair': args.pair, 'method': 'classic tri-training', 'n_seeds': len(recs),
               'round0_ensemble_control': {k: agg(['round0_ensemble', 'our_split'], k)
                                           for k in ('auc', 'macro_f1', 'minority_recall')},
               'our_split': {k: agg(['our_split'], k)
                             for k in ('auc', 'macro_f1', 'minority_recall')},
               'final_round_pairwise_agreement':
                   [r['diagnostics'][-1]['pairwise_agreement'] for r in recs if r['diagnostics']]}
    if any('official_split' in r for r in recs):
        summary['official_split'] = {k: agg(['official_split'], k)
                                     for k in ('auc', 'macro_f1', 'minority_recall')}
        summary['round0_ensemble_official'] = {k: agg(['round0_ensemble', 'official_split'], k)
                                               for k in ('auc', 'macro_f1', 'minority_recall')}
    json.dump(summary, open(os.path.join(args.out_dir, f'SUMMARY_{args.pair}.json'), 'w'), indent=2)

    print('\n' + '=' * 80)
    print(f'{args.pair}  CLASSIC TRI-TRAINING  n_seeds={len(recs)}  R={args.rounds}')
    a0, s0 = agg(['round0_ensemble', 'our_split'], 'auc')
    a1, s1 = agg(['our_split'], 'auc')
    f0, _ = agg(['round0_ensemble', 'our_split'], 'macro_f1')
    f1, _ = agg(['our_split'], 'macro_f1')
    print(f'  round-0 ensemble CONTROL : AUC {a0:.4f}+-{s0:.4f}  macroF1 {f0*100:.1f}')
    print(f'  after tri-training       : AUC {a1:.4f}+-{s1:.4f}  macroF1 {f1*100:.1f}')
    print(f'  adaptation effect (AUC)  : {a1 - a0:+.4f}   <- isolates adaptation from ensembling')
    print(f'  final pairwise agreement : {summary["final_round_pairwise_agreement"]}')
    print('    (agreement near 1.00 => diversity collapsed => this is ensemble self-training,')
    print('     not tri-training. Report that honestly if it happens.)')
    if 'official_split' in summary:
        a, s = agg(['official_split'], 'auc'); f, _ = agg(['official_split'], 'macro_f1')
        print(f'  OFFICIAL HatEval         : AUC {a:.4f}+-{s:.4f}  macroF1 {f*100:.1f}')
        print('  (published, zero human labels: Bose no-adapt 51.3, best UDA 51.4, '
              'Antypas 55.0, our DAPT 51.5)')
    print('=' * 80)


if __name__ == '__main__':
    main()
