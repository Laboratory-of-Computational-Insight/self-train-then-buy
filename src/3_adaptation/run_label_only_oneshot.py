#!/usr/bin/env python3
"""
LABEL-ONLY active learning with SINGLE-MODEL LLM-ENTROPY acquisition.

THE BASELINE
  Buy human labels for the target examples the TEACHER is least certain about -- highest
  binary entropy of the LLaMA-3 probability -- then train BERT from M0 on those gold labels
  ONLY. No pseudo-labels, no distillation, no BERT signal in the acquisition rule, no
  committee. "BERT on LLaMA-chosen paid samples."

WHY IT MATTERS FOR THE PAPER
  The paid table currently has single-model BERT uncertainty (bert_entropy), two-model
  committee rules (jsd, kld) and random, but no single-model LLM rule. Adding it completes the
  acquisition ablation:
      single-model BERT   (bert_entropy)
      single-model LLM    (llama_entropy)   <-- this script
      two-model committee (jsd / kld)
      no model            (random)
  If llama_entropy matches the committee, the second model is not needed for acquisition --
  the same "is the committee necessary?" question the paper asks, answered on the paid side.

WHY ONE TRAINING PER BUDGET IS SOUND HERE
  Two different arguments, and they are not equally strong -- stated separately so neither is
  overclaimed:

  llama_entropy -- EXACT.
  uncertainty_score('llama_entropy', ...) = binent(p_llama). It ignores the BERT predictions
  entirely, so the acquisition score is FIXED across rounds. In run_label_only.run_al the
  round-k selection is "top-b of the not-yet-labeled by score", so with a constant score the
  accumulated set after k rounds is exactly argsort(-score)[:k*b], in that order. Since
  train_bert shuffles with random_state=seed, identical rows in identical order with the same
  seed give an identical model. We therefore compute each budget directly instead of
  replaying the rounds. This is a provable identity, not a shortcut -- it does NOT hold for
  jsd/kld/bert_entropy, whose scores depend on the evolving model.

  random -- DISTRIBUTIONALLY EQUIVALENT, not identical. uncertainty_score('random', ...) draws
  fresh uniform values, so the sequential version re-draws every round and accumulates a
  uniformly random subset of size k*b; the one-shot version draws once and takes the top B,
  which is also a uniformly random subset of size B. Same estimator, different realization.
  Averaged over three seeds this is the same quantity, but individual cells will not match a
  sequential run digit-for-digit, and we do not claim they should.

FIDELITY
  Selection uses the shared uncertainty_score (stable argsort, as in run_al). Training uses
  the shared source_bert.train_bert from M0, unchanged. Metrics are the harness's.
  Gold labels are the true target labels, exactly as run_al uses them.

USAGE
  LABELER=llama3raw python -u src/3_adaptation/run_label_only_oneshot.py \
      --pair davidson_to_hateval --budgets 200 1000 2000 --seeds 42 43 44
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import torch

from source_bert import (              # noqa: E402
    load_domain_pair_data, train_bert, predict_probs, compute_metrics,
    resolve_base_model, load_base_model)
from acquisition_rules import uncertainty_score        # noqa: E402
from dapt_tapt import full_metrics, official_hateval_test  # noqa: E402

DATASETS = ('davidson', 'hateval', 'hatexplain')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True)
    ap.add_argument('--criterion', default='llama_entropy',
                    help='any MODEL-INDEPENDENT rule; llama_entropy is the point of this script')
    ap.add_argument('--budgets', type=int, nargs='+', default=[200, 1000, 2000])
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--out-dir', default='results/label_only/oneshot')
    args = ap.parse_args()

    if args.criterion not in ('llama_entropy', 'random'):
        print(f'REFUSING: {args.criterion} depends on the evolving BERT model, so budgets are '
              f'NOT independent and this script would be wrong. Use run_label_only.py.',
              file=sys.stderr)
        sys.exit(2)

    src, tgt = args.pair.split('_to_')
    assert src in DATASETS and tgt in DATASETS
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    U, test = load_domain_pair_data(src, tgt)
    U = U.reset_index(drop=True)                       # same as run_al
    off = official_hateval_test() if tgt == 'hateval' else None
    base = resolve_base_model(src)

    text = U['data'].values
    y = U['label'].values.astype(int)
    llama = U['llama_prob_1'].values.astype(float)

    # M0 reference (budget 0)
    M0, tok0 = load_base_model(base, device)
    p0 = predict_probs(M0, U, tok0, device)
    m0 = full_metrics(test['label'].values, predict_probs(M0, test, tok0, device))
    m0_off = full_metrics(off['label'].values, predict_probs(M0, off, tok0, device)) if off is not None else None
    del M0
    if device == 'cuda':
        torch.cuda.empty_cache()
    print(f'[{args.pair}] device={device} pool={len(U)} test={len(test)}'
          + (f' official={len(off)}' if off is not None else '')
          + f'  criterion={args.criterion}', flush=True)
    print(f'  M0 (budget 0): our AUC={m0["auc"]:.4f}', flush=True)

    # acquisition order -- computed ONCE because the score is model-independent
    score = uncertainty_score(args.criterion, p0, llama, rng=np.random.default_rng(0))
    order = np.argsort(-score, kind='stable')          # same tie-breaking as run_al
    print(f'  acquisition order fixed; score range {score.min():.4f}..{score.max():.4f}', flush=True)

    for seed in args.seeds:
        out_f = os.path.join(args.out_dir, f'al_{args.criterion}_{args.pair}_s{seed}.json')
        if os.path.exists(out_f):
            print(f'  seed {seed}: cached', flush=True)
            continue
        rec = {'pair': args.pair, 'seed': seed, 'criterion': args.criterion,
               'method': 'label-only AL, single-model LLM entropy acquisition, gold only',
               'n_pool': int(len(U)), 'budget_0': {'our_split': m0}, 'by_budget': {}}
        if m0_off:
            rec['budget_0']['official_split'] = m0_off

        for B in args.budgets:
            idx = order[:B]
            train_df = pd.DataFrame({'data': text[idx], 'label': y[idx]})   # TRUE labels, gold only
            if train_df['label'].nunique() < 2:
                rec['by_budget'][B] = {'error': 'single class'}
                print(f'    B={B}: single class, skipped', flush=True)
                continue
            t0 = time.time()
            M, tok = train_bert(train_df, base, device, seed)
            r = {'n_gold': int(B), 'pos_rate_of_gold': float(y[idx].mean()),
                 'sec': round(time.time() - t0, 1),
                 'our_split': full_metrics(test['label'].values, predict_probs(M, test, tok, device))}
            if off is not None:
                r['official_split'] = full_metrics(off['label'].values,
                                                   predict_probs(M, off, tok, device))
            del M
            if device == 'cuda':
                torch.cuda.empty_cache()
            rec['by_budget'][B] = r
            msg = f"    B={B:5} our_auc={r['our_split']['auc']:.4f} macroF1={r['our_split']['macro_f1']*100:.1f}"
            if off is not None:
                msg += (f" | OFFICIAL auc={r['official_split']['auc']:.4f} "
                        f"macroF1={r['official_split']['macro_f1']*100:.1f}")
            print(msg + f"  gold_pos={r['pos_rate_of_gold']:.3f} ({r['sec']}s)", flush=True)

        json.dump(rec, open(out_f, 'w'), indent=2)

    # ---- summary ----
    recs = []
    for seed in args.seeds:
        f = os.path.join(args.out_dir, f'al_{args.criterion}_{args.pair}_s{seed}.json')
        if os.path.exists(f):
            recs.append(json.load(open(f)))
    if not recs:
        return
    summ = {'pair': args.pair, 'criterion': args.criterion, 'n_seeds': len(recs), 'by_budget': {}}
    print('\n' + '=' * 84)
    print(f'{args.pair}  LABEL-ONLY AL, {args.criterion}  n_seeds={len(recs)}  (gold only, no pseudo-labels)')
    print(f"{'gold':>6}{'our AUC':>16}{'our macroF1':>14}" + (f"{'OFF AUC':>14}{'OFF macroF1':>14}" if recs[0].get('budget_0', {}).get('official_split') else ''))
    for B in args.budgets:
        oa = [r['by_budget'][str(B)]['our_split']['auc'] for r in recs
              if str(B) in r['by_budget'] and 'our_split' in r['by_budget'][str(B)]]
        of = [r['by_budget'][str(B)]['our_split']['macro_f1'] for r in recs
              if str(B) in r['by_budget'] and 'our_split' in r['by_budget'][str(B)]]
        if not oa:
            continue
        row = f'{B:>6}{np.mean(oa):>10.4f}+-{np.std(oa):.3f}{np.mean(of)*100:>12.1f}'
        entry = {'our_auc': [float(np.mean(oa)), float(np.std(oa))],
                 'our_macro_f1': [float(np.mean(of)), float(np.std(of))]}
        xa = [r['by_budget'][str(B)]['official_split']['auc'] for r in recs
              if str(B) in r['by_budget'] and 'official_split' in r['by_budget'][str(B)]]
        xf = [r['by_budget'][str(B)]['official_split']['macro_f1'] for r in recs
              if str(B) in r['by_budget'] and 'official_split' in r['by_budget'][str(B)]]
        if xa:
            row += f'{np.mean(xa):>14.4f}{np.mean(xf)*100:>14.1f}'
            entry['official_auc'] = [float(np.mean(xa)), float(np.std(xa))]
            entry['official_macro_f1'] = [float(np.mean(xf)), float(np.std(xf))]
        summ['by_budget'][B] = entry
        print(row)
    print('=' * 84)
    json.dump(summ, open(os.path.join(args.out_dir, f'SUMMARY_{args.criterion}_{args.pair}.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
