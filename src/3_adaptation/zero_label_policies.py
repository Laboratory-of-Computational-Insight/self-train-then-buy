"""Night-25 · HYBRID first-PHASE ablation.

Question: does the hybrid (self-train -> buy gold) win depend on WHICH criterion runs the
first (self-training) phase, and does a single strong model (LLaMA distillation) or a FAIR
single BERT (top-K, size-matched) match/beat the 2-model agreement filter as Phase 1?

Phase-1 (ST) arms (all use the SAME tau mechanism as `agreement`, each on its own signal):
  jsd_agree    2-model, low-epistemic (JSD), SIZE-MATCHED to agreement (JSD scale != |Δp|)  [BERT pseudo, K rounds]
  llama_conf   1-model LLaMA distillation: llama_conf >= tau, LLaMA labels                  [K=1, strong-labeler distill]
  bert_conf    1-model BERT: conf >= tau (SAME tau as agreement)                            [BERT pseudo, K rounds]
  (the |Δp|-agreement reference is REUSED from results/run25/hybrid_2000 -- not rerun here.)

Phase-2 (AL) arms (the agreed acquisition set; NO disagreement/high_conf_disagree):
  jsd, kld, random, bert_entropy

Each round buys `b` gold labels by the phase-2 criterion, trains from M0 on (phase-1 pseudo UNION gold;
gold overrides pseudo BY POSITION), Kal rounds -> b*Kal gold (default 200 x 10 = 200..2000). Logs AUC AND
minority recall every round. Phase-1 is cached once per (pair,seed,st_crit) and reused across phase-2 arms.
Restart-safe, one JSON per (pair,seed). Reuses the locked harness + official uncertainty policies.

CLI: python src/3_adaptation/zero_label_policies.py --pair hateval_to_davidson --seeds 42 43 44 --b 200 --Kal 10
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, argparse, time
from datetime import datetime
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from source_bert import (load_domain_pair_data, train_bert, predict_probs, compute_metrics,
                                load_base_model, save_seed_payload, load_seed_payload, resolve_base_model)
from acquisition_rules import uncertainty_score, uncertainty_components

DEFAULT_OUT = 'results/zero_label_policies'
ST_ARMS = ['jsd_agree', 'llama_conf', 'bert_conf']        # agreement (|Δp|) reference reused from hybrid_2000
AL_ARMS = ['jsd', 'kld', 'random', 'bert_entropy']        # agreed acquisition set (no disagreement/HCD)


def minrec(y, p):
    yhat = (p >= 0.5).astype(int); minc = 0 if y.mean() >= 0.5 else 1
    m = y == minc
    return float((yhat[m] == minc).mean()) if m.any() else float('nan')


def st_select_pos(criterion, p_bert, llama, tau):
    """Pool positions for a BERT-label first-phase criterion, using the SAME tau mechanism as `agreement`.
    Reproduces the pure-ST benchmarks (run_label_only.selftrain_select) exactly."""
    conf = np.maximum(p_bert, 1 - p_bert)
    mask = np.zeros(len(p_bert), dtype=bool)
    if criterion == 'bert_conf':                                   # 1-model BERT: SAME tau on BERT confidence
        return np.where(conf >= tau)[0]
    if criterion == 'jsd_agree':                                   # 2-model: JSD analog of agreement, SIZE-MATCHED
        n_agree = int(((1.0 - np.abs(p_bert - llama)) >= tau).sum())    # match agreement's set size (fair relabel)
        if n_agree > 0:
            _, _, epist = uncertainty_components(p_bert, llama)         # JSD scale != |Δp| scale, so relabel by size
            mask[np.argsort(epist)[:min(n_agree, len(epist))]] = True
        return np.where(mask)[0]
    raise ValueError(criterion)


def phase1_bert(U, test, base, device, criterion, K, tau, seed, p0, auc0):
    """Iterative BERT self-training (jsd_agree / bert_conf_topK); BERT pseudo-labels; recompute each round."""
    text = U['data'].values; llama = U['llama_prob_1'].values.astype(float); y = U['label'].values.astype(int)
    yt = test['label'].values.astype(int)
    p = p0.copy(); traj = [{'round': 0, 'auc': float(auc0), 'n_sel': 0}]; pseudo_df = None
    for k in range(1, K + 1):
        sel = st_select_pos(criterion, p, llama, tau)
        bert_pred = (p >= 0.5).astype(int)
        if len(sel) < 10 or len(np.unique(bert_pred[sel])) < 2:
            traj.append({'round': k, 'error': 'degenerate', 'n_sel': int(len(sel))}); break
        pseudo_df = pd.DataFrame({'data': text[sel], 'label': bert_pred[sel]}, index=np.asarray(sel))
        pacc = float((bert_pred[sel] == y[sel]).mean())
        t0 = time.time(); M, tok = train_bert(pseudo_df, base, device, seed)
        auc = float(compute_metrics(yt, predict_probs(M, test, tok, device))['auc'])
        p = predict_probs(M, U, tok, device); del M; torch.cuda.empty_cache()
        traj.append({'round': k, 'auc': auc, 'n_sel': int(len(sel)), 'pseudo_acc': pacc, 'sec': round(time.time() - t0, 1)})
    return p, pseudo_df, traj


def phase1_llama(U, test, base, device, tau, seed, p0, auc0):
    """LLaMA-confidence distillation: 1 round, LLaMA labels on the high-LLaMA-confidence set."""
    text = U['data'].values; llama = U['llama_prob_1'].values.astype(float); y = U['label'].values.astype(int)
    yt = test['label'].values.astype(int)
    conf = np.maximum(llama, 1 - llama); sel = np.where(conf >= tau)[0]
    llama_pred = (llama >= 0.5).astype(int)
    traj = [{'round': 0, 'auc': float(auc0), 'n_sel': 0}]
    if len(sel) < 10 or len(np.unique(llama_pred[sel])) < 2:
        return p0.copy(), None, traj + [{'round': 1, 'error': 'degenerate', 'n_sel': int(len(sel))}]
    pseudo_df = pd.DataFrame({'data': text[sel], 'label': llama_pred[sel]}, index=np.asarray(sel))
    pacc = float((llama_pred[sel] == y[sel]).mean())
    t0 = time.time(); M, tok = train_bert(pseudo_df, base, device, seed)
    auc = float(compute_metrics(yt, predict_probs(M, test, tok, device))['auc'])
    p = predict_probs(M, U, tok, device); del M; torch.cuda.empty_cache()
    traj.append({'round': 1, 'auc': auc, 'n_sel': int(len(sel)), 'pseudo_acc': pacc, 'sec': round(time.time() - t0, 1)})
    return p, pseudo_df, traj


def phase2(U, test, base, device, pseudo_df, p_after, criterion, b, K_al, seed):
    """Active learning: accumulate gold by `criterion`; train from M0 on (pseudo UNION gold) each round."""
    text = U['data'].values; y = U['label'].values.astype(int); llama = U['llama_prob_1'].values.astype(float)
    yt = test['label'].values.astype(int); n = len(U)
    p = p_after.copy(); rng = np.random.default_rng(seed + 7); labeled = []; traj = []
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
            base_df = pseudo_df.loc[pseudo_df.index.difference(gold_idx)]     # gold overrides pseudo BY POSITION
            train_df = pd.concat([base_df, gold_df], ignore_index=True)
        else:
            train_df = gold_df
        if train_df['label'].nunique() < 2:
            traj.append({'n_gold': len(labeled), 'error': 'single class'}); continue
        M, tok = train_bert(train_df, base, device, seed)
        pt = predict_probs(M, test, tok, device)
        auc = float(compute_metrics(yt, pt)['auc']); mr = minrec(yt, pt)
        p = predict_probs(M, U, tok, device); del M; torch.cuda.empty_cache()
        traj.append({'n_gold': len(labeled), 'auc': auc, 'minrec': mr, 'n_train': int(len(train_df))})
    return traj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', required=True)
    ap.add_argument('--tau', type=float, default=0.85)
    ap.add_argument('--K', type=int, default=6)        # phase-1 iterations for the BERT arms
    ap.add_argument('--b', type=int, default=200)      # gold bought per phase-2 round
    ap.add_argument('--Kal', type=int, default=10)     # phase-2 rounds  -> b*Kal gold (200..2000)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--st-arms', nargs='+', default=ST_ARMS)
    ap.add_argument('--al-arms', nargs='+', default=AL_ARMS)
    ap.add_argument('--out-dir', default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    src, _, tgt = args.pair.partition('_to_')
    U, test = load_domain_pair_data(src, tgt)
    base = resolve_base_model(src)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M0, tok0 = load_base_model(base, device)
    p0 = predict_probs(M0, U, tok0, device)
    auc0 = float(compute_metrics(test['label'].values.astype(int), predict_probs(M0, test, tok0, device))['auc'])
    del M0; torch.cuda.empty_cache()
    print(f"\n[Hybrid-STphase · {args.pair}] pool={len(U)} test={len(test)} M0 AUC={auc0:.4f} "
          f"tau={args.tau} K={args.K} b={args.b} Kal={args.Kal}\n"
          f"  ST arms={args.st_arms}  AL arms={args.al_arms}\n", flush=True)

    for seed in args.seeds:
        payload = load_seed_payload(args.pair, seed, args.out_dir); payload.setdefault('runs', {})
        payload['mode'] = 'zero_label_policies'
        p1_cache = {}                                  # st_criterion -> (p_after, pseudo_df, traj1)
        for st_crit in args.st_arms:
            for al_crit in args.al_arms:
                arm = f'{st_crit}__{al_crit}'
                if arm in payload['runs'] and payload['runs'][arm].get('phase2'):
                    print(f"  skip {arm} s{seed}"); continue
                if st_crit not in p1_cache:
                    if st_crit == 'llama_conf':
                        p1_cache[st_crit] = phase1_llama(U, test, base, device, args.tau, seed, p0, auc0)
                    else:
                        p1_cache[st_crit] = phase1_bert(U, test, base, device, st_crit, args.K, args.tau, seed, p0, auc0)
                    print(f"  s{seed} phase1[{st_crit}] end AUC={p1_cache[st_crit][2][-1].get('auc', '-')}", flush=True)
                p_after, pseudo_df, traj1 = p1_cache[st_crit]
                traj2 = phase2(U, test, base, device, pseudo_df, p_after, al_crit, args.b, args.Kal, seed)
                payload['runs'][arm] = {'arm': arm, 'st': st_crit, 'al': al_crit, 'phase1': traj1, 'phase2': traj2}
                payload['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_seed_payload(args.pair, seed, payload, args.out_dir)
                last = traj2[-1] if traj2 else {}
                print(f"  s{seed} {arm:>26s}: AUC={last.get('auc', float('nan')):.4f} "
                      f"minrec={last.get('minrec', float('nan')):.3f} @ {last.get('n_gold', 0)} gold", flush=True)
    print("\nDone.", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
