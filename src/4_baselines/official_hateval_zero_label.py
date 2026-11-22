#!/usr/bin/env python3
"""
LLaMA->BERT distillation (the paper's zero-human-label "free" arm), evaluated on BOTH
  (a) our own HatEval test split  -- used as a CORRECTNESS GATE, and
  (b) the OFFICIAL SemEval-2019 Task 5 HatEval test partition -- the number we actually want.

WHY
  Prior cross-dataset work on these corpora (Bose et al. 2021; Antypas & Camacho-Collados 2023)
  evaluates on the official HatEval test partition and reports macro-F1. Our HatEval splits are
  a 2,000/5,000/2,000 re-split carved out of the official TRAIN partition, so the official TEST
  partition is entirely unseen by us and can be scored as a clean held-out benchmark. HatEval is
  the only one of our three corpora where this is possible: its labels ship natively binary, so
  no binarization choice can diverge between papers (Davidson and HateXplain differ by 25-58
  points of class prior across papers and are therefore permanently incomparable).

WHAT IS COMPARED (all rows at ZERO purchased human labels, same test set)
  Bose 2021  HateBERT no adaptation .................. 51.3 macro-F1
  Bose 2021  HateBERT + MLM-on-target (best UDA) ..... 51.4
  Bose 2021  PBLM / PERL / HATN / AAD ................ 49.9 - 50.4
  Antypas 2023  BERT davidson->hateval ............... 55
  OURS  source-only BERT ............................. (eval_official_hateval.py)
  OURS  raw LLaMA-3 teacher .......................... (eval_official_hateval.py)
  OURS  LLaMA->BERT distillation ..................... << THIS SCRIPT >>
  Their numbers are quoted from their published tables; nothing of theirs is re-run here.

FIDELITY
  Training and inference are the harness's own functions (source_bert.train_bert /
  predict_probs), and the selection rule is copied from zero_label_policies.phase1_llama:
  select pool items with LLaMA confidence max(q,1-q) >= tau, label them (q >= 0.5), fine-tune
  from M0 for 3 epochs. Nothing is reimplemented.

GATE (per pair, mean over seeds; script marks the run FAILED if violated)
  our-split distillation AUC must reproduce the published free-arm value:
      davidson_to_hateval    0.771
      hatexplain_to_hateval  0.767
  tolerance 0.010 (this is a retrain, so seed-level noise is expected; the mean must land)

USAGE
  python -u src/4_baselines/official_hateval_zero_label.py --pair davidson_to_hateval --seeds 42 43 44
  (LABELER=llama3raw must be set; that is the free/raw 10-vote signal the paper reports)
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import torch

from source_bert import (          # noqa: E402
    load_domain_pair_data, train_bert, predict_probs, compute_metrics, resolve_base_model)
from sklearn.metrics import roc_auc_score, f1_score, recall_score   # noqa: E402

SIG = 'data/full/signals'
GATE_OUR_AUC = {'davidson_to_hateval': 0.771, 'hatexplain_to_hateval': 0.767}
GATE_TOL = 0.010
VOTE_COLS = [f'prob_Q{i}_1' for i in range(1, 11)]

# published prior-work numbers, official HatEval test, zero human labels (for the printed summary)
PRIOR = [('Bose 2021  HateBERT, no adaptation', 51.3),
         ('Bose 2021  HateBERT + MLM-on-target (best UDA)', 51.4),
         ('Bose 2021  PBLM / PERL / HATN / AAD', None),
         ('Antypas 2023  BERT (davidson->hateval)', 55.0)]


def official_hateval_test():
    """Official SemEval-2019 HatEval test partition, as shipped with the raw 10-vote LLaMA signal."""
    d = pd.read_csv(f'{SIG}/log_2_llama3raw_hateval_labeled.csv', low_memory=False)
    d = d[d['split'] == 'test'].copy().reset_index(drop=True)
    have = [c for c in VOTE_COLS if c in d.columns]
    # same raw-mean construction as analysis/build_llama3_scores.py
    d['llama_prob_1'] = d[have].astype(float).clip(1e-6, 1 - 1e-6).mean(axis=1)
    return d


def full_metrics(y, p):
    y = np.asarray(y).astype(int)
    yhat = (p >= 0.5).astype(int)
    minority = int(np.argmin(np.bincount(y, minlength=2)))
    return {'auc': float(roc_auc_score(y, p)),
            'macro_f1': float(f1_score(y, yhat, average='macro')),
            'minority_recall': float(recall_score(y, yhat, pos_label=minority)),
            'n': int(len(y))}


def distill_one_seed(U, test, off, base, device, tau, seed):
    """phase1_llama (zero_label_policies.py:78-93), with a second evaluation set bolted on."""
    text = U['data'].values
    llama = U['llama_prob_1'].values.astype(float)
    y = U['label'].values.astype(int)

    conf = np.maximum(llama, 1 - llama)
    sel = np.where(conf >= tau)[0]
    llama_pred = (llama >= 0.5).astype(int)
    if len(sel) < 10 or len(np.unique(llama_pred[sel])) < 2:
        return {'error': 'degenerate', 'n_sel': int(len(sel))}

    pseudo_df = pd.DataFrame({'data': text[sel], 'label': llama_pred[sel]},
                             index=np.asarray(sel))
    pseudo_acc = float((llama_pred[sel] == y[sel]).mean())

    t0 = time.time()
    M, tok = train_bert(pseudo_df, base, device, seed)          # harness function, unmodified
    train_s = time.time() - t0

    m_our = full_metrics(test['label'].values, predict_probs(M, test, tok, device))
    m_off = full_metrics(off['label'].values, predict_probs(M, off, tok, device))

    del M
    if device == 'cuda':
        torch.cuda.empty_cache()

    return {'n_sel': int(len(sel)), 'pseudo_acc': pseudo_acc,
            'train_sec': round(train_s, 1), 'our_split': m_our, 'official_split': m_off}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True, choices=list(GATE_OUR_AUC))
    ap.add_argument('--tau', type=float, default=0.85)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--out-dir', default='results/official_hateval/zero_label')
    ap.add_argument('--smoke', action='store_true',
                    help='tiny subset + 1 seed, to verify the code path end-to-end on CPU. '
                         'Numbers from a smoke run are meaningless and are NOT written to disk.')
    args = ap.parse_args()

    if os.environ.get('LABELER') != 'llama3raw':
        print('WARNING: LABELER != llama3raw -- the paper\'s free arm uses the raw 10-vote mean.',
              file=sys.stderr, flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    src, tgt = args.pair.split('_to_')
    assert tgt == 'hateval', 'only HatEval-target pairs can be scored on the official partition'

    U, test = load_domain_pair_data(src, tgt)
    off = official_hateval_test()
    base = resolve_base_model(src)

    if args.smoke:
        U, test, off = U.head(120).copy(), test.head(80).copy(), off.head(80).copy()
        args.seeds = args.seeds[:1]
        print('*** SMOKE MODE: tiny subset, 1 seed, results NOT saved ***', flush=True)
    print(f'[{args.pair}] device={device} pool={len(U)} our_test={len(test)} '
          f'official_test={len(off)} base={base}', flush=True)

    # sanity: the official test must not overlap the adaptation pool
    overlap = len(set(U['data'].astype(str).str.strip()) &
                  set(off['data'].astype(str).str.strip()))
    print(f'[{args.pair}] pool/official-test text overlap = {overlap}', flush=True)

    per_seed = {}
    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'distill_{args.pair}_s{seed}.json')
        if args.smoke:
            r = distill_one_seed(U, test, off, base, device, args.tau, seed)
            print('SMOKE RESULT (meaningless numbers, code path only):')
            print(json.dumps(r, indent=2))
            print('\n*** SMOKE PASSED — pipeline runs end-to-end ***')
            return
        if os.path.exists(out_f):                      # restart-safe: one cell per file
            per_seed[seed] = json.load(open(out_f))
            print(f'  seed {seed}: cached', flush=True)
            continue
        print(f'  seed {seed}: training ...', flush=True)
        r = distill_one_seed(U, test, off, base, device, args.tau, seed)
        r.update({'pair': args.pair, 'seed': seed, 'tau': args.tau,
                  'pool_official_overlap': overlap, 'base_model': base})
        json.dump(r, open(out_f, 'w'), indent=2)
        per_seed[seed] = r
        if 'error' not in r:
            print(f"    our AUC={r['our_split']['auc']:.4f} | "
                  f"OFFICIAL AUC={r['official_split']['auc']:.4f} "
                  f"macroF1={r['official_split']['macro_f1']*100:.1f} "
                  f"minrec={r['official_split']['minority_recall']:.3f} "
                  f"({r['train_sec']}s)", flush=True)

    good = [r for r in per_seed.values() if 'error' not in r]
    if not good:
        print('ALL SEEDS DEGENERATE -- nothing to report', flush=True)
        return

    def agg(split, key):
        v = [r[split][key] for r in good]
        return float(np.mean(v)), float(np.std(v))

    our_auc_m, our_auc_s = agg('our_split', 'auc')
    exp = GATE_OUR_AUC[args.pair]
    gate_ok = abs(our_auc_m - exp) <= GATE_TOL

    summary = {'pair': args.pair, 'n_seeds': len(good), 'seeds': sorted(per_seed),
               'gate': {'our_split_auc_mean': our_auc_m, 'expected': exp,
                        'tol': GATE_TOL, 'pass': bool(gate_ok)},
               'our_split': {k: agg('our_split', k) for k in ('auc', 'macro_f1', 'minority_recall')},
               'official_split': {k: agg('official_split', k)
                                  for k in ('auc', 'macro_f1', 'minority_recall')}}
    json.dump(summary, open(os.path.join(args.out_dir, f'SUMMARY_{args.pair}.json'), 'w'), indent=2)

    print('\n' + '=' * 78)
    print(f'{args.pair}   LLaMA->BERT distillation   n_seeds={len(good)}')
    print('=' * 78)
    print(f"[GATE] our-split AUC = {our_auc_m:.4f} +- {our_auc_s:.4f} "
          f"(published {exp}) -> {'PASS' if gate_ok else 'FAIL'}")
    if not gate_ok:
        print('  !! Gate failed: this run does not reproduce the published free arm.')
        print('     Do NOT use the official-split number below.')
    print(f'\nOFFICIAL HatEval test (zero human labels):')
    for name, v in PRIOR:
        print(f'  {name:52}{"49.9-50.4" if v is None else f"{v:.1f}":>10}')
    om, osd = agg('official_split', 'macro_f1')
    am, asd = agg('official_split', 'auc')
    rm, rsd = agg('official_split', 'minority_recall')
    print(f'  {"OURS  LLaMA->BERT distillation":52}{om*100:10.1f}  '
          f'(+-{osd*100:.1f})   AUC {am:.3f}+-{asd:.3f}  minrec {rm:.3f}+-{rsd:.3f}')
    print('=' * 78)
    print('Prior numbers quoted from published tables; nothing of theirs was re-run.')
    print('Source models differ (our Davidson binarization vs theirs) -> pipeline-vs-pipeline.')


if __name__ == '__main__':
    main()
