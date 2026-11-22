#!/usr/bin/env python3
"""
The HYBRID (self-train-then-buy) evaluated on the OFFICIAL SemEval-2019 HatEval test partition.

WHY
  The paper's headline result is the hybrid: LLM pseudo-supervision first, then purchased gold
  labels, reaching ~.899 mean AUC at 2,000 labels with the fixed random-acquisition rule. That
  number is currently measured only on our own 2,000/5,000/2,000 re-split of HatEval, which we
  carved out of the official TRAIN partition. A reader may reasonably ask whether the headline
  survives on the standard benchmark. This script answers that: it re-runs the hybrid and scores
  every budget point on the official test partition as well as on ours.

  Note this is an EXTERNAL-VALIDITY check on our own claim, not a prior-work comparison. No
  cross-dataset hate-speech study we are aware of purchases target labels, so the paid-budget
  rows have no published counterpart at any budget.

WHY IT IS VALID
  Our HatEval splits come from the official TRAIN partition, so the official TEST partition is
  unseen. Verified earlier: zero text overlap between the official test file used here and our
  adaptation pool.

FIDELITY
  Phase 1 is zero_label_policies.phase1_llama (LLaMA-confidence distillation, one round,
  tau=0.85). Phase 2 reproduces zero_label_policies.phase2 exactly -- same acquisition
  scoring via uncertainty_score, same "gold overrides pseudo by pool position" rule, same
  retrain-from-M0-each-round, same b and K_al -- with one addition: each round is ALSO scored on
  the official test set. Nothing about the training path is changed, so our-split numbers must
  reproduce the paper's.

GATES
  G1  phase-1 (distillation) AUC on OUR split must reproduce the published free-arm value
        davidson_to_hateval 0.771 | hatexplain_to_hateval 0.767   (tol 0.010)
  G2  the final-budget our-split AUC must land near the paper's hybrid value for that pair;
      reported, not enforced, because the paper's headline is a mean over six pairs.

USAGE
  LABELER=llama3raw python -u src/4_baselines/official_hateval_hybrid.py \
      --pair davidson_to_hateval --al-arm random --b 200 --Kal 10 --seeds 42 43 44
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import torch

from source_bert import (              # noqa: E402
    load_domain_pair_data, train_bert, predict_probs, compute_metrics, resolve_base_model,
    load_base_model)
from zero_label_policies import phase1_llama, uncertainty_score   # noqa: E402
from dapt_tapt import full_metrics                              # noqa: E402
from sklearn.metrics import roc_auc_score                                       # noqa: E402

SIG = 'data/full/signals'
VOTE_COLS = [f'prob_Q{i}_1' for i in range(1, 11)]
GATE_PHASE1 = {'davidson_to_hateval': 0.771, 'hatexplain_to_hateval': 0.767}
# Paper's hybrid llama_conf__jsd our-split AUC, recomputed from the shipped per-seed JSON.
# Used as a phase-2 gate: our re-run must reproduce these before the official-split numbers
# from the same run may be used.
GATE_PHASE2_JSD = {'davidson_to_hateval':   {200: 0.7745, 1000: 0.8188, 2000: 0.8705},
                   'hatexplain_to_hateval': {200: 0.7675, 1000: 0.8104, 2000: 0.8654}}
GATE_TOL = 0.010


def official_hateval_test():
    d = pd.read_csv(f'{SIG}/log_2_llama3raw_hateval_labeled.csv', low_memory=False)
    d = d[d['split'] == 'test'].copy().reset_index(drop=True)
    have = [c for c in VOTE_COLS if c in d.columns]
    d['llama_prob_1'] = d[have].astype(float).clip(1e-6, 1 - 1e-6).mean(axis=1)
    return d


def phase2_dual(U, test, off, base, device, pseudo_df, p_after, criterion, b, K_al, seed):
    """zero_label_policies.phase2, with the official test set scored at every budget."""
    text = U['data'].values
    y = U['label'].values.astype(int)
    llama = U['llama_prob_1'].values.astype(float)
    yt = test['label'].values.astype(int)
    yo = off['label'].values.astype(int)
    n = len(U)
    p = p_after.copy()
    rng = np.random.default_rng(seed + 7)      # same offset as the original
    labeled, traj = [], []

    for k in range(1, K_al + 1):
        lab_set = set(labeled)
        avail = np.array([i for i in range(n) if i not in lab_set])
        if len(avail) == 0:
            break
        score = uncertainty_score(criterion, p, llama, rng)[avail]
        pick = avail[np.argsort(-score, kind='stable')[:b]]
        labeled.extend(pick.tolist())
        gold_idx = np.asarray(labeled)
        gold_df = pd.DataFrame({'data': text[gold_idx], 'label': y[gold_idx]})
        if pseudo_df is not None and len(pseudo_df):
            base_df = pseudo_df.loc[pseudo_df.index.difference(gold_idx)]
            train_df = pd.concat([base_df, gold_df], ignore_index=True)
        else:
            train_df = gold_df
        if train_df['label'].nunique() < 2:
            traj.append({'n_gold': len(labeled), 'error': 'single class'})
            continue

        t0 = time.time()
        M, tok = train_bert(train_df, base, device, seed)
        pt = predict_probs(M, test, tok, device)
        po = predict_probs(M, off, tok, device)
        rec = {'n_gold': len(labeled), 'n_train': int(len(train_df)),
               'sec': round(time.time() - t0, 1),
               'our_split': full_metrics(yt, pt),
               'official_split': full_metrics(yo, po)}
        p = predict_probs(M, U, tok, device)
        del M
        if device == 'cuda':
            torch.cuda.empty_cache()
        traj.append(rec)
        print(f"      gold={rec['n_gold']:5} our_auc={rec['our_split']['auc']:.4f} "
              f"| OFFICIAL auc={rec['official_split']['auc']:.4f} "
              f"macroF1={rec['official_split']['macro_f1']*100:.1f} ({rec['sec']}s)", flush=True)
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True, choices=list(GATE_PHASE1))
    ap.add_argument('--al-arm', default='random',
                    help="acquisition rule; 'random' is the paper's fixed-rule headline")
    ap.add_argument('--tau', type=float, default=0.85)
    ap.add_argument('--b', type=int, default=200)
    ap.add_argument('--Kal', type=int, default=10)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--out-dir', default='results/official_hateval/hybrid')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    src, tgt = args.pair.split('_to_')
    assert tgt == 'hateval'

    U, test = load_domain_pair_data(src, tgt)
    off = official_hateval_test()
    base = resolve_base_model(src)
    overlap = len(set(U['data'].astype(str).str.strip()) &
                  set(off['data'].astype(str).str.strip()))
    print(f'[{args.pair}] device={device} pool={len(U)} our_test={len(test)} '
          f'official={len(off)} arm={args.al_arm} b={args.b} Kal={args.Kal} '
          f'pool/official overlap={overlap}', flush=True)

    M0, tok0 = load_base_model(base, device)
    p0 = predict_probs(M0, U, tok0, device)
    auc0 = float(compute_metrics(test['label'].values.astype(int),
                                 predict_probs(M0, test, tok0, device))['auc'])
    del M0
    if device == 'cuda':
        torch.cuda.empty_cache()
    print(f'  M0 our-split AUC = {auc0:.4f}', flush=True)

    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'hybrid_{args.pair}_{args.al_arm}_s{seed}.json')
        if os.path.exists(out_f):
            print(f'  seed {seed}: cached', flush=True)
            continue

        print(f'  seed {seed}: phase 1 (LLaMA-confidence distillation) ...', flush=True)
        p_after, pseudo_df, traj1 = phase1_llama(U, test, base, device, args.tau, seed, p0, auc0)
        p1_auc = traj1[-1].get('auc')
        exp = GATE_PHASE1[args.pair]
        gate = p1_auc is not None and abs(p1_auc - exp) <= GATE_TOL
        print(f"    [G1] phase-1 our-split AUC = {p1_auc if p1_auc is None else f'{p1_auc:.4f}'} "
              f"(published {exp}) -> {'PASS' if gate else 'CHECK'}", flush=True)
        if pseudo_df is None:
            print('    phase 1 degenerate; skipping seed', flush=True)
            continue

        print(f'  seed {seed}: phase 2 ({args.al_arm}, b={args.b} x {args.Kal}) ...', flush=True)
        traj2 = phase2_dual(U, test, off, base, device, pseudo_df, p_after,
                            args.al_arm, args.b, args.Kal, seed)

        json.dump({'pair': args.pair, 'seed': seed, 'al_arm': args.al_arm,
                   'tau': args.tau, 'b': args.b, 'Kal': args.Kal,
                   'pool_official_overlap': overlap,
                   'M0_our_auc': auc0, 'phase1_our_auc': p1_auc,
                   'phase1_gate_expected': exp, 'phase1_gate_pass': bool(gate),
                   'phase2': traj2}, open(out_f, 'w'), indent=2)
        print(f'    wrote {out_f}', flush=True)

    # ---- summary across seeds ----
    recs = []
    for seed in args.seeds:
        f = os.path.join(args.out_dir, f'hybrid_{args.pair}_{args.al_arm}_s{seed}.json')
        if os.path.exists(f):
            recs.append(json.load(open(f)))
    if not recs:
        return

    budgets = sorted({r['n_gold'] for rec in recs for r in rec['phase2'] if 'our_split' in r})
    summary = {'pair': args.pair, 'al_arm': args.al_arm, 'n_seeds': len(recs), 'by_budget': {}}
    print('\n' + '=' * 88)
    print(f'{args.pair}  HYBRID ({args.al_arm})  n_seeds={len(recs)}')
    print(f"{'gold':>6}{'our AUC':>18}{'OFFICIAL AUC':>20}{'OFFICIAL macroF1':>20}")
    for b in budgets:
        ours = [r['our_split']['auc'] for rec in recs for r in rec['phase2']
                if r.get('n_gold') == b and 'our_split' in r]
        offa = [r['official_split']['auc'] for rec in recs for r in rec['phase2']
                if r.get('n_gold') == b and 'official_split' in r]
        offf = [r['official_split']['macro_f1'] for rec in recs for r in rec['phase2']
                if r.get('n_gold') == b and 'official_split' in r]
        summary['by_budget'][b] = {
            'our_auc': [float(np.mean(ours)), float(np.std(ours))],
            'official_auc': [float(np.mean(offa)), float(np.std(offa))],
            'official_macro_f1': [float(np.mean(offf)), float(np.std(offf))]}
        gate = ''
        if args.al_arm == 'jsd':
            exp = GATE_PHASE2_JSD.get(args.pair, {}).get(b)
            if exp is not None:
                ok = abs(np.mean(ours) - exp) <= GATE_TOL
                gate = f"   [gate {exp:.4f} -> {'PASS' if ok else 'FAIL'}]"
                summary['by_budget'][b]['gate'] = {'expected': exp, 'pass': bool(ok)}
        print(f'{b:>6}{np.mean(ours):>12.4f}+-{np.std(ours):.3f}'
              f'{np.mean(offa):>14.4f}+-{np.std(offa):.3f}'
              f'{np.mean(offf)*100:>15.1f}+-{np.std(offf)*100:.1f}{gate}')
    print('=' * 88)
    print('NOTE: the paid-budget regime has no published counterpart -- no cross-dataset')
    print('      hate-speech study we are aware of purchases target labels. These rows are an')
    print('      external-validity check on our own headline, not a prior-work comparison.')
    json.dump(summary, open(os.path.join(args.out_dir,
              f'SUMMARY_{args.pair}_{args.al_arm}.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
