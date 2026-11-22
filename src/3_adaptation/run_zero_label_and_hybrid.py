"""Night-25 · TRUE-FREE RECOVERY (self-training + hybrid) on the genuinely label-free LLaMA signal.

Runs on the raw 10-vote LLaMA-3 mean (LABELER=llama3raw) — no in-domain LR, no target-train gold.
BERT M0 is source-trained and applied cross-domain (unchanged). Only the LLaMA signal q differs.

EFFICIENCY (the point Gal raised): phase-1 of the hybrid IS the pure self-training. We compute each
phase-1 arm ONCE per (pair, seed) and reuse it (a) as the pure-ST / distillation result, and (b) as
the starting model for phase-2. Nothing is trained twice.

  PURE self-training arms (phase-1 trajectory, rounds 0..K = the free ST curve):
    jsd_agree   2-model JSD agreement, BERT pseudo-labels, K rounds      (uses q)
    bert_conf   1-model BERT confidence >= tau, BERT pseudo-labels        (q-independent)
    random      random subset (size-matched to bert_conf), BERT pseudo    (q-independent)
    llama_conf  LLaMA distillation ("ST with q"): LLaMA labels, 1 round   (uses q)

  HYBRID = phase-1 ST  ->  phase-2 buy gold (b per round, Kal rounds -> b*Kal gold), retrain from M0 on
  (phase-1 pseudo UNION gold; gold overrides pseudo by position). Phase-1 arms: jsd_agree, llama_conf.
    Phase-2 (acquisition) arms:
      jsd            epistemic committee query (JSD = BALD)                 [the 2-model query]
      kld            KL committee divergence                                [2nd 2-model signal; paper's "2-model = best of jsd/kld"]
      bert_entropy   single-model entropy                                   [vanilla single-model baseline]
      random         plain random                                          [floor]
      random_matched random matched to jsd's per-round class composition    [oracle control: is jsd's minority edge real skill or label mix?]

CLI: python src/3_adaptation/run_zero_label_and_hybrid.py --pair hateval_to_davidson --seeds 42 43 44
     (set LABELER=llama3raw for the FREE signal; LABELER=llama3 for the calibrated control.)
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys, argparse, time, gc
from datetime import datetime
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from source_bert import (load_domain_pair_data, train_bert, predict_probs, compute_metrics,
                                load_base_model, save_seed_payload, load_seed_payload, resolve_base_model)
from acquisition_rules import uncertainty_score
from zero_label_policies import phase1_bert, phase1_llama, minrec   # reuse the tested phase-1 primitives

PURE_ST_ARMS = ['jsd_agree', 'bert_conf', 'random', 'llama_conf']   # pure ST arms (NO |Δp| agreement); llama_conf = LLaMA-label distillation
HYBRID_ST_ARMS = ['jsd_agree', 'llama_conf']              # phase-1 arms that then buy gold in phase-2
AL_ARMS = ['jsd', 'kld', 'bert_entropy', 'random', 'random_matched']   # jsd runs first (schedule for random_matched)
REF = 'jsd'


def _p1_cache_paths(out_dir, pair, seed, arm):
    """Where phase-1 outputs (pool predictions + pseudo-labeled dataset) are persisted for restart reuse."""
    d = os.path.join(out_dir, 'p1cache'); os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, f'{pair}_s{seed}_{arm}')
    return stem + '_pafter.npy', stem + '_pseudo.pkl'


def _strat_draw(avail, y, minc, n_min, n_maj, rng):
    mn = avail[y[avail] == minc]; mj = avail[y[avail] != minc]
    dm = rng.choice(mn, min(n_min, len(mn)), replace=False) if len(mn) else np.array([], int)
    dj = rng.choice(mj, min(n_maj, len(mj)), replace=False) if len(mj) else np.array([], int)
    return np.concatenate([dm, dj]).astype(int)


def phase1_random(U, test, base, device, K, tau, seed, p0, auc0):
    """Pure-ST random arm: each round pick a random subset SIZE-MATCHED to bert_conf; BERT pseudo-labels."""
    text = U['data'].values; y = U['label'].values.astype(int); yt = test['label'].values.astype(int)
    p = p0.copy(); rng = np.random.default_rng(seed)
    traj = [{'round': 0, 'auc': float(auc0), 'n_sel': 0}]; pseudo_df = None
    for k in range(1, K + 1):
        conf = np.maximum(p, 1 - p); n = int((conf >= tau).sum())
        mask = np.zeros(len(p), dtype=bool)
        if n > 0:
            mask[rng.choice(len(p), size=min(n, len(p)), replace=False)] = True
        sel = np.where(mask)[0]; bert_pred = (p >= 0.5).astype(int)
        if len(sel) < 10 or len(np.unique(bert_pred[sel])) < 2:
            traj.append({'round': k, 'error': 'degenerate', 'n_sel': int(len(sel))}); break
        pseudo_df = pd.DataFrame({'data': text[sel], 'label': bert_pred[sel]}, index=np.asarray(sel))
        pacc = float((bert_pred[sel] == y[sel]).mean())
        M, tok = train_bert(pseudo_df, base, device, seed)
        auc = float(compute_metrics(yt, predict_probs(M, test, tok, device))['auc'])
        p = predict_probs(M, U, tok, device); del M; torch.cuda.empty_cache()
        traj.append({'round': k, 'auc': auc, 'n_sel': int(len(sel)), 'pseudo_acc': pacc})
    return p, pseudo_df, traj


def compute_phase1(st_crit, U, test, base, device, K, tau, seed, p0, auc0):
    if st_crit == 'llama_conf':
        return phase1_llama(U, test, base, device, tau, seed, p0, auc0)
    if st_crit == 'random':
        return phase1_random(U, test, base, device, K, tau, seed, p0, auc0)
    return phase1_bert(U, test, base, device, st_crit, K, tau, seed, p0, auc0)   # jsd_agree / bert_conf


def phase2(U, test, base, device, pseudo_df, p_after, criterion, b, K_al, seed, minc, schedule=None):
    """Buy gold by `criterion`; retrain from M0 on (phase-1 pseudo UNION gold) each round. Records class mix."""
    text = U['data'].values; y = U['label'].values.astype(int); llama = U['llama_prob_1'].values.astype(float)
    yt = test['label'].values.astype(int); n = len(U)
    p = p_after.copy(); rng = np.random.default_rng(seed + 7); labeled = []; traj = []
    for k in range(1, K_al + 1):
        avail = np.array([i for i in range(n) if i not in set(labeled)])
        if len(avail) == 0:
            break
        if criterion == 'random_matched':
            if schedule is None or k - 1 >= len(schedule):
                break
            n_min_k, n_maj_k = schedule[k - 1]
            pick = _strat_draw(avail, y, minc, n_min_k, n_maj_k, rng)
        else:
            score = uncertainty_score(criterion, p, llama, rng)[avail]
            pick = avail[np.argsort(-score, kind='stable')[:b]]
        labeled.extend(pick.tolist())
        n_min_pick = int((y[pick] == minc).sum()); n_maj_pick = int(len(pick) - n_min_pick)
        gold_idx = np.asarray(labeled)
        gold_df = pd.DataFrame({'data': text[gold_idx], 'label': y[gold_idx]})
        if pseudo_df is not None and len(pseudo_df):
            base_df = pseudo_df.loc[pseudo_df.index.difference(gold_idx)]        # gold overrides pseudo BY POSITION
            train_df = pd.concat([base_df, gold_df], ignore_index=True)
        else:
            train_df = gold_df
        if train_df['label'].nunique() < 2:
            traj.append({'n_gold': len(labeled), 'error': 'single class',
                         'n_min_pick': n_min_pick, 'n_maj_pick': n_maj_pick}); continue
        M, tok = train_bert(train_df, base, device, seed)
        pt = predict_probs(M, test, tok, device)
        auc = float(compute_metrics(yt, pt)['auc']); mr = minrec(yt, pt)
        p = predict_probs(M, U, tok, device)
        # --- SELECTION AUDIT (additive; changes no computation) ---
        _pk = np.asarray(pick)
        _tacc = float((((llama[_pk] >= 0.5).astype(int)) == y[_pk]).mean()) if len(_pk) else float('nan')
        _n_had = 0; _wrong = 0
        if pseudo_df is not None and len(pseudo_df):
            _pidx = set(pseudo_df.index.tolist())
            for _i in _pk.tolist():
                if _i in _pidx:
                    _n_had += 1
                    if int(pseudo_df.loc[_i, 'label']) != int(y[_i]):
                        _wrong += 1
        # --- end selection audit ---
        traj.append({'n_gold': len(labeled), 'auc': auc, 'minrec': mr, 'n_train': int(len(train_df)),
                     'n_min_pick': n_min_pick, 'n_maj_pick': n_maj_pick,
                     'pick_idx': _pk.tolist(),
                     'teacher_acc_on_pick': _tacc,
                     'n_pick_with_pseudo': int(_n_had),
                     'n_pick_pseudo_wrong': int(_wrong)})
        del M, tok, train_df, gold_df; gc.collect(); torch.cuda.empty_cache()
    return traj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', required=True)
    ap.add_argument('--tau', type=float, default=0.85)
    ap.add_argument('--K', type=int, default=6)          # phase-1 rounds for the iterative BERT arms
    ap.add_argument('--b', type=int, default=200)        # gold bought per phase-2 round
    ap.add_argument('--Kal', type=int, default=10)       # phase-2 rounds -> b*Kal gold (200..2000)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--pure-arms', nargs='*', default=PURE_ST_ARMS)
    ap.add_argument('--hybrid-st-arms', nargs='*', default=HYBRID_ST_ARMS)
    ap.add_argument('--al-arms', nargs='+', default=AL_ARMS)
    ap.add_argument('--out-dir', default='results/zero_label_and_hybrid')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    src, _, tgt = args.pair.partition('_to_')
    if not tgt:
        raise ValueError('--pair must be src_to_tgt')
    U, test = load_domain_pair_data(src, tgt)
    base = resolve_base_model(src)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M0, tok0 = load_base_model(base, device)
    p0 = predict_probs(M0, U, tok0, device)
    auc0 = float(compute_metrics(test['label'].values.astype(int), predict_probs(M0, test, tok0, device))['auc'])
    del M0; torch.cuda.empty_cache()
    y_pool = U['label'].values.astype(int)
    minc = int(np.argmin(np.bincount(y_pool, minlength=2)))       # pool minority class (for random_matched)
    print(f"\n[FREE-RECOVERY · {args.pair}] LABELER={os.environ.get('LABELER','llama')} pool={len(U)} test={len(test)} "
          f"M0 AUC={auc0:.4f} tau={args.tau} K={args.K} b={args.b} Kal={args.Kal}\n"
          f"  pure-ST={args.pure_arms}  hybrid phase-1={args.hybrid_st_arms}  phase-2={args.al_arms}\n", flush=True)

    # union of phase-1 arms to compute once (pure-only U hybrid phase-1)
    all_p1 = list(dict.fromkeys(list(args.pure_arms) + list(args.hybrid_st_arms)))

    for seed in args.seeds:
        payload = load_seed_payload(args.pair, seed, args.out_dir)
        payload.setdefault('pure_st', {}); payload.setdefault('hybrid', {})
        payload['mode'] = 'run_zero_label_and_hybrid'; payload['minc'] = minc
        p1_cache = {}                                            # arm -> (p_after, pseudo_df, traj1)  computed ONCE

        # ---- phase-1 for every needed arm (this IS the pure self-training result). The phase-1 pool
        #      predictions + pseudo-labeled dataset are PERSISTED, so a requeue resumes phase-2 WITHOUT
        #      retraining phase-1 (Gal's efficiency ask). ----
        for arm in all_p1:
            if arm in p1_cache:
                continue
            done = arm in payload['pure_st'] and 'traj' in payload['pure_st'][arm]
            if done and arm not in args.hybrid_st_arms:
                continue   # pure-only arm already saved and not needed for phase-2
            pa_path, ps_path = _p1_cache_paths(args.out_dir, args.pair, seed, arm)
            if done and os.path.exists(pa_path):                        # resume: reuse saved phase-1 model output + pseudo set
                p_after = np.load(pa_path)
                pseudo_df = pd.read_pickle(ps_path) if os.path.exists(ps_path) else None
                p1_cache[arm] = (p_after, pseudo_df, payload['pure_st'][arm]['traj'])
                print(f"  s{seed} phase-1[{arm}] reused from cache", flush=True)
                continue
            print(f"  s{seed} phase-1[{arm}] ...", flush=True)
            t0 = time.time()
            p_after, pseudo_df, traj1 = compute_phase1(arm, U, test, base, device, args.K, args.tau, seed, p0, auc0)
            p1_cache[arm] = (p_after, pseudo_df, traj1)
            payload['pure_st'][arm] = {'traj': traj1, 'sec': round(time.time() - t0, 1)}
            np.save(pa_path, np.asarray(p_after, dtype=float))          # cache phase-1 pool predictions
            if pseudo_df is not None:
                pseudo_df.to_pickle(ps_path)                            # cache phase-1 pseudo dataset (pool-position index preserved)
            save_seed_payload(args.pair, seed, payload, args.out_dir)
            print(f"    end AUC={traj1[-1].get('auc', '-')}", flush=True)

        # ---- phase-2 (hybrid): jsd first (schedule), then the rest incl random_matched ----
        for st_crit in args.hybrid_st_arms:
            p_after, pseudo_df, _ = p1_cache[st_crit]
            order = [REF] + [a for a in args.al_arms if a != REF]      # jsd first -> its schedule feeds random_matched
            schedule = None
            for al_crit in order:
                arm = f'{st_crit}__{al_crit}'
                if arm in payload['hybrid'] and payload['hybrid'][arm].get('phase2'):
                    if al_crit == REF:                                # rebuild schedule from cached jsd run
                        schedule = [(r['n_min_pick'], r['n_maj_pick']) for r in payload['hybrid'][arm]['phase2']
                                    if 'n_min_pick' in r]
                    print(f"  skip {arm} s{seed}"); continue
                sched = schedule if al_crit == 'random_matched' else None
                traj2 = phase2(U, test, base, device, pseudo_df, p_after, al_crit, args.b, args.Kal, seed, minc, sched)
                if al_crit == REF:
                    schedule = [(r['n_min_pick'], r['n_maj_pick']) for r in traj2 if 'n_min_pick' in r]
                payload['hybrid'][arm] = {'arm': arm, 'st': st_crit, 'al': al_crit, 'phase2': traj2}
                payload['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_seed_payload(args.pair, seed, payload, args.out_dir)
                last = traj2[-1] if traj2 else {}
                print(f"  s{seed} {arm:>26s}: AUC={last.get('auc', float('nan')):.4f} "
                      f"minrec={last.get('minrec', float('nan')):.3f} @ {last.get('n_gold', 0)} gold", flush=True)
    print("\nDone.", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
