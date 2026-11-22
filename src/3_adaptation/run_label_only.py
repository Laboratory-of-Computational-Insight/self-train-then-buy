"""Night-23 — PURE textbook loops: self-training (no human labels) & active learning, comparing selection criteria.

Start state = source-trained BERT M0 (`{src}_base.pth`, trained on the SOURCE train split). M0 predicts the target
pool U (val) + test by INFERENCE = the clean init BERT state (we do NOT use the CSV bert_prob_1). LLaMA's
predictions are precomputed and FROZEN; only BERT updates each round, so the committee criteria
(agreement / disagreement / high_conf_disagree) are RECOMPUTED every round from the updated BERT vs frozen LLaMA.

ROUND 0 = M0 baseline test AUC (source model, no adaptation) — the common start for every criterion.

SELF-TRAINING (zero human labels), K rounds, THRESHOLD selection, swept over --conf-thrs:
  each round: predict U with current BERT -> select ALL x whose criterion clears the bar -> pseudo-label with
  BERT's class -> retrain from M0 -> eval test AUC -> re-predict U.
  criteria: bert_conf (conf>=tau), agreement (DAS>=tau), random (size-matched to bert_conf).
  cell key = 'selftrain__{criterion}__t{tau}'.

ACTIVE LEARNING (oracle/true labels), K rounds, top-b:
  criteria: uncertainty, disagreement, high_conf_disagree, random.  cell key = 'al__{criterion}'.

M0 is loaded ONCE per (pair) and its init predictions (p0) + baseline AUC (auc0) are reused across all seeds /
criteria / thresholds. Restart-safe one JSON per (pair,seed). Reuses the locked harness.

CLI:
  python src/3_adaptation/run_label_only.py --pair davidson_to_hateval --concept selftrain \
      --seeds 42 43 44 --conf-thrs 0.65 0.85 0.90 --K 6
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, time, argparse
from datetime import datetime
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from source_bert import (load_domain_pair_data, train_bert, predict_probs, compute_metrics,
                                load_base_model, save_seed_payload, load_seed_payload, resolve_base_model)
from acquisition_rules import uncertainty_score, uncertainty_components
from test_predictions import save_test_preds

DEFAULT_OUT = 'results/label_only/round_by_round'
# SL: agreement = LOW epistemic; jsd_agree = official low-epistemic analog (select where JSD <= 1-tau).
SELFTRAIN_CRITERIA = ['bert_conf', 'agreement', 'jsd_agree', 'random']
# AL: disagreement measured as JSD & KLD (official) + entropy decomposition + single-model entropy + references.
AL_CRITERIA = ['jsd', 'kld', 'total_entropy', 'aleatoric', 'bert_entropy', 'random',
               'disagreement', 'high_conf_disagree']


# --- pure-numpy selection logic (unit-testable without torch) ---
def selftrain_select(criterion, p_bert, llama, conf_thr, rng):
    conf = np.maximum(p_bert, 1 - p_bert)
    if criterion == 'bert_conf':
        mask = conf >= conf_thr
    elif criterion == 'agreement':
        mask = (1.0 - np.abs(p_bert - llama)) >= conf_thr          # DAS >= tau
    elif criterion == 'jsd_agree':                                 # official low-epistemic, SIZE-MATCHED to agreement
        n_agree = int(((1.0 - np.abs(p_bert - llama)) >= conf_thr).sum())   # match agreement's set size (fair relabel)
        _, _, epist = uncertainty_components(p_bert, llama)
        mask = np.zeros(len(p_bert), dtype=bool)
        if n_agree > 0:
            mask[np.argsort(epist)[:min(n_agree, len(epist))]] = True       # lowest-epistemic n_agree samples
    elif criterion == 'random':
        n = int((conf >= conf_thr).sum())                          # size-match to bert_conf this round
        mask = np.zeros(len(p_bert), dtype=bool)
        if n > 0:
            mask[rng.choice(len(p_bert), size=min(n, len(p_bert)), replace=False)] = True
    else:
        raise ValueError(criterion)
    return np.where(mask)[0]


def al_score(criterion, p_bert, llama, rng):
    """AL acquisition score via the shared official policies (jsd/kld/entropy/...)."""
    return uncertainty_score(criterion, p_bert, llama, rng)


def run_selftrain(U, test, base, device, criterion, K, conf_thr, seed, p0, auc0, save_fn=None):
    llama = U['llama_prob_1'].values.astype(float)
    y = U['label'].values.astype(int); text = U['data'].values
    p = p0.copy()                                                  # start from M0's predictions
    rng = np.random.default_rng(seed)
    rounds = [{'round': 0, 'auc': float(auc0), 'n_sel': 0, 'pseudo_acc': None}]   # M0 baseline
    last_pt = None
    for k in range(1, K + 1):
        sel = selftrain_select(criterion, p, llama, conf_thr, rng)
        bert_pred = (p >= 0.5).astype(int)
        if len(sel) < 10 or len(np.unique(bert_pred[sel])) < 2:
            rounds.append({'round': k, 'error': 'too few / single class', 'n_sel': int(len(sel))}); break
        train_df = pd.DataFrame({'data': text[sel], 'label': bert_pred[sel]})
        pacc = float((bert_pred[sel] == y[sel]).mean())
        t0 = time.time(); M, tok = train_bert(train_df, base, device, seed)
        pt = predict_probs(M, test, tok, device); auc = float(compute_metrics(test['label'].values, pt)['auc'])
        p = predict_probs(M, U, tok, device); del M; torch.cuda.empty_cache(); last_pt = pt
        rounds.append({'round': k, 'auc': auc, 'n_sel': int(len(sel)), 'pseudo_acc': pacc,
                       'sec': round(time.time() - t0, 1)})
        print(f"  [st {criterion} t{conf_thr}] r{k}: AUC={auc:.4f} n_sel={len(sel)} pacc={pacc:.3f}", flush=True)
    if save_fn is not None and last_pt is not None:
        save_fn(last_pt)
    return {'concept': 'selftrain', 'criterion': criterion, 'conf_thr': float(conf_thr), 'K': K, 'rounds': rounds}


def run_al(U, test, base, device, criterion, K, b, seed, p0, auc0, save_fn=None):
    U = U.reset_index(drop=True)
    llama = U['llama_prob_1'].values.astype(float); y = U['label'].values.astype(int); text = U['data'].values
    p = p0.copy()
    rng = np.random.default_rng(seed); labeled = []; rounds = [{'round': 0, 'auc': float(auc0), 'n_labeled': 0}]
    n = len(U); last_pt = None
    for k in range(1, K + 1):
        lab_set = set(labeled)
        avail = np.array([i for i in range(n) if i not in lab_set])
        if len(avail) == 0:
            break
        score = al_score(criterion, p, llama, rng)[avail]
        pick = avail[np.argsort(-score, kind='stable')[:b]]
        labeled.extend(pick.tolist())
        train_df = pd.DataFrame({'data': text[labeled], 'label': y[labeled]})    # TRUE labels
        if train_df['label'].nunique() < 2:
            rounds.append({'round': k, 'error': 'single class', 'n_labeled': len(labeled)}); continue
        t0 = time.time(); M, tok = train_bert(train_df, base, device, seed)
        pt = predict_probs(M, test, tok, device); auc = float(compute_metrics(test['label'].values, pt)['auc'])
        p = predict_probs(M, U, tok, device); del M; torch.cuda.empty_cache(); last_pt = pt
        rounds.append({'round': k, 'auc': auc, 'n_labeled': len(labeled), 'sec': round(time.time() - t0, 1)})
        print(f"  [al {criterion}] r{k}: AUC={auc:.4f} n_labeled={len(labeled)}", flush=True)
    if save_fn is not None and last_pt is not None:
        save_fn(last_pt)
    return {'concept': 'al', 'criterion': criterion, 'K': K, 'b': b, 'rounds': rounds}


def _done(cell):
    if not isinstance(cell, dict):
        return False
    rs = cell.get('rounds', [])
    if any('error' in r for r in rs):
        return True                                               # terminal error -> don't re-run
    return any(r.get('round') == cell.get('K') and 'auc' in r for r in rs)   # completed all K rounds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', required=True)
    ap.add_argument('--concept', default='selftrain', choices=['selftrain', 'al'])
    ap.add_argument('--criteria', nargs='+', default=None)
    ap.add_argument('--K', type=int, default=None)
    ap.add_argument('--conf-thrs', type=float, nargs='+', default=[0.65, 0.85, 0.90])
    ap.add_argument('--b', type=int, default=100)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--out-dir', default=DEFAULT_OUT)
    ap.add_argument('--save-preds', action='store_true', help='dump per-cell test predictions for bootstrap CIs (task 2b)')
    args = ap.parse_args()

    src, _, tgt = args.pair.partition('_to_')
    if not tgt:
        raise ValueError('--pair must be src_to_tgt')
    target_val, target_test = load_domain_pair_data(src, tgt)
    base = resolve_base_model(src)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # M0 loaded ONCE per pair; init predictions + baseline AUC are deterministic -> reused across seeds/criteria.
    M0, tok0 = load_base_model(base, device)
    p0 = predict_probs(M0, target_val, tok0, device)
    auc0 = float(compute_metrics(target_test['label'].values, predict_probs(M0, target_test, tok0, device))['auc'])
    del M0; torch.cuda.empty_cache()
    print(f"\n{'='*72}\nPURE {args.concept} · {args.pair} · seeds={args.seeds}\n{'='*72}", flush=True)
    print(f"M0={base}; pool={len(target_val)} test={len(target_test)}; ROUND-0 M0 baseline AUC={auc0:.4f}", flush=True)

    if args.concept == 'selftrain':
        criteria = args.criteria or SELFTRAIN_CRITERIA; K = args.K or 6; thrs = args.conf_thrs
    else:
        criteria = args.criteria or AL_CRITERIA; K = args.K or 5; thrs = [None]

    for seed in args.seeds:
        payload = load_seed_payload(args.pair, seed, args.out_dir); payload.setdefault('runs', {})
        payload['mode'] = 'run_label_only'
        for crit in criteria:
            for thr in thrs:
                key = (f'selftrain__{crit}__t{thr:.2f}' if args.concept == 'selftrain' else f'al__{crit}')
                if _done(payload['runs'].get(key)):
                    print(f"skip {key} s{seed} (done)"); continue
                print(f"\n--- {key} · seed {seed} ---", flush=True)
                sink = None
                if args.save_preds:
                    _yt = target_test['label'].values.astype(int)
                    sink = (lambda p, _k=key, _s=seed: save_test_preds(args.out_dir, args.pair, _s, _k, _yt, p))
                try:
                    if args.concept == 'selftrain':
                        cell = run_selftrain(target_val, target_test, base, device, crit, K, thr, seed, p0, auc0, save_fn=sink)
                    else:
                        cell = run_al(target_val, target_test, base, device, crit, K, args.b, seed, p0, auc0, save_fn=sink)
                except Exception as e:
                    torch.cuda.empty_cache()
                    cell = {'concept': args.concept, 'criterion': crit, 'conf_thr': thr, 'error': f'crash: {e}'}
                payload['runs'][key] = cell
                payload['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_seed_payload(args.pair, seed, payload, args.out_dir)
    print("\nDone.", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
