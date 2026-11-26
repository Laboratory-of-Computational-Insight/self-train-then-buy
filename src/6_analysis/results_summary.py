#!/usr/bin/env python3
"""One-shot summary of the EACL camera-ready experiments (commitments 12 and 13), in the paper's table format.

Part 1 — weaker teachers on the six benchmark transfers (Tables 3-5 format), per teacher:
  LLaMA-3 (paper, run25/free_recovery/llama3raw), OLMo-7B-0724-Instruct (run27/.../olmo7biraw),
  OLMo-1B-0724-Instruct (run27/.../olmo1biraw); label-only = run25/al_2000 (random).
Part 2 — ToxiGen targets (Dolma-clean split), per source x teacher: results/toxigen/<labeler>/,
  label-only = run28/toxigen/labelonly.

The paper reports mean AUC over three seeds and uses the best evaluated zero-label policy as the reference for each transfer.
On the six benchmark transfers, the candidates include BERT self-training and the four prior-work baselines.
B× is the first budget on the 200-label grid whose mean AUC exceeds the reference.
The hybrid comparisons here start from LLM distillation. "Best rule" takes the highest AUC at each budget
across JSD, random, and teacher-entropy acquisition.
Purchase audit (meta-review W1, per teacher): share of purchased examples whose teacher label is wrong
(1 - teacher_acc_on_pick), and share that replace a wrong pseudo-label (n_pick_pseudo_wrong / n_gold), pooled over
transfers, seeds and budgets. Missing runs are reported as missing, never filled in.

  python3 src/6_analysis/results_summary.py      # prints, and writes tables/generated/results_summary.md
"""
import glob, json, os
from statistics import mean

import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from appendix_tables import baseline_vals, pooled_vals

R = 'results'; D = 'data/textfree'
BENCH = ['davidson_to_hateval', 'hateval_to_davidson', 'davidson_to_hatexplain', 'hatexplain_to_davidson',
         'hateval_to_hatexplain', 'hatexplain_to_hateval']
LLAMA3_RUNS = f'{R}/zero_label_and_hybrid/llama3raw'
TEACHERS = [('LLaMA-3', 'llama3raw', LLAMA3_RUNS),
            ('OLMo-7B-Instruct', 'olmo7biraw', f'{R}/zero_label_and_hybrid/olmo7biraw'),
            ('OLMo-1B-Instruct', 'olmo1biraw', f'{R}/zero_label_and_hybrid/olmo1biraw')]
RULES = ['jsd', 'random', 'llama_entropy']
OUT_MD = 'tables/generated/results_summary.md'
lines = []


def say(s=''):
    print(s); lines.append(s)


def raw_auc(tag, ds):
    """Raw ten-prompt teacher AUC on the target test split the runs use."""
    if ds == 'hateval':
        p = f'{D}/hateval_{tag}_run_run_test.csv'
        if not os.path.exists(p): return None
        d = pd.read_csv(p); return roc_auc_score(d.label, d.llama_prob_1)
    p = f'{D}/log_2_{tag}_{ds}_labeled.csv'
    if not os.path.exists(p): return None
    d = pd.read_csv(p); d = d[d.split == 'test']; return roc_auc_score(d.label, d.prob_log_1)


def load_runs(d, pair):
    out = []
    for s in (42, 43, 44):
        f = f'{d}/{pair}_s{s}.json'
        if os.path.exists(f):
            try: out.append(json.load(open(f)))
            except json.JSONDecodeError: pass        # a file being written right now
    return out


def mean_last(R_, arm):
    v = [r['pure_st'][arm]['traj'][-1].get('auc') for r in R_ if arm in r.get('pure_st', {})]
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def best_zero_label(pair, candidates):
    """Select the strongest evaluated policy at full AUC precision."""
    if pair in BENCH:
        baseline_runs = {
            'Multi-source pooling': pooled_vals(pair),
            'DAPT/TAPT': baseline_vals('dapt_tapt', pair),
            'UDALM': baseline_vals('udalm', pair),
            'Tri-training': baseline_vals('tri_training', pair),
        }
        baselines = {name: mean(aucs) for name, aucs in baseline_runs.items() if aucs}
        candidates = {**candidates, **baselines}
    scores = {name: auc for name, auc in candidates.items() if auc is not None and not np.isnan(auc)}
    best = max(scores, key=scores.get)
    return best, scores[best]


def curves(R_):
    c = {}
    for rule in RULES:
        arm = f'llama_conf__{rule}'
        per = [{p['n_gold']: p['auc'] for p in r['hybrid'][arm]['phase2']} for r in R_
               if arm in r.get('hybrid', {}) and r['hybrid'][arm].get('phase2') and r['hybrid'][arm]['phase2'][-1]['n_gold'] == 2000]
        if per: c[rule] = ({b: float(np.mean([p[b] for p in per])) for b in sorted(per[0])}, len(per))
    return c


def audit(R_, rule):
    n = wrong = repl = 0
    for r in R_:
        for p in r.get('hybrid', {}).get(f'llama_conf__{rule}', {}).get('phase2', []):
            if 'teacher_acc_on_pick' not in p: continue
            k = len(p.get('pick_idx', [])) or 200
            n += k; wrong += (1 - p['teacher_acc_on_pick']) * k; repl += p.get('n_pick_pseudo_wrong', 0)
    return (wrong / n, repl / n) if n else (None, None)


def cross(c, ref):
    return next((b for b in sorted(c) if c[b] > ref), None)


def fmt(x, nd=3):
    return '—' if x is None else (f'{x:.{nd}f}'.lstrip('0') if isinstance(x, float) else str(x))


def summarize(name, tag, d, pairs, labelonly):
    rows = []
    for pair in pairs:
        src, tgt = pair.split('_to_'); R_ = load_runs(d, pair)
        if not R_: rows.append(dict(pair=pair, missing=True)); continue
        src_auc = float(np.mean([r['pure_st']['llama_conf']['traj'][0]['auc'] for r in R_ if 'llama_conf' in r.get('pure_st', {})] or [np.nan]))
        dist, nd = mean_last(R_, 'llama_conf'); agr, _ = mean_last(R_, 'jsd_agree')
        pacc = [r['pure_st']['llama_conf']['traj'][1].get('pseudo_acc') for r in R_
                if len(r.get('pure_st', {}).get('llama_conf', {}).get('traj', [])) > 1]
        pacc = [x for x in pacc if x is not None]
        raw = raw_auc(tag, tgt)
        candidates = {'raw teacher': raw, 'agreement ST': agr, 'LLM distill': dist, 'source BERT': src_auc}
        if pair in BENCH:
            candidates['BERT ST'] = mean_last(load_runs(LLAMA3_RUNS, pair), 'bert_conf')[0]
        ref_name, ref = best_zero_label(pair, candidates)
        c = curves(R_)
        env = {b: max(c[r][0][b] for r in c) for b in c['random'][0]} if 'random' in c else {}
        lo = labelonly.get(pair)
        rows.append(dict(pair=pair, seeds=len(R_), src=src_auc, raw=raw, agr=agr, dist=dist, n_dist=nd,
                         pacc=float(np.mean(pacc)) if pacc else None, ref=ref, ref_name=ref_name,
                         env=env, rnd=c.get('random', ({}, 0))[0], n_rules=len(c),
                         bx_env=cross(env, ref) if env else None, bx_rnd=cross(c['random'][0], ref) if 'random' in c else None,
                         bx_lo=cross({b: v for b, v in lo.items() if b % 200 == 0}, ref) if lo else None))
    say(f'### {name}  ({d})')
    say('| transfer | seeds | source BERT | raw teacher | distill | kept pseudo-label acc. | best zero-label | B× best rule | B× random | B× label-only | hybrid @2,000 | gain |')
    say('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        if r.get('missing'): say(f"| {r['pair']} | 0 | missing | | | | | | | | | |"); continue
        h = r['env'].get(2000)
        say(f"| {r['pair']} | {r['seeds']} | {fmt(r['src'])} | {fmt(r['raw'])} | {fmt(r['dist']) if r['n_dist'] else 'did not train'} | "
            f"{fmt(r['pacc'], 2) if r['pacc'] is not None else '—'} | {fmt(r['ref'])} ({r['ref_name']}) | {fmt(r['bx_env'])} | {fmt(r['bx_rnd'])} | "
            f"{fmt(r['bx_lo']) if r['bx_lo'] else ('never' if labelonly.get(r['pair']) else '—')} | {fmt(h)} | {fmt(None if h is None else h - r['ref'])} |")
    ok = [r for r in rows if not r.get('missing') and r['env']]
    if ok:
        m = lambda k: float(np.mean([r[k] for r in ok if r[k] is not None])) if any(r[k] is not None for r in ok) else None
        say(f"Mean over {len(ok)} transfers: raw {fmt(m('raw'))}, distill {fmt(m('dist'))}, best zero-label {fmt(m('ref'))}; "
            + ', '.join(f"best rule @{b} {fmt(float(np.mean([r['env'][b] for r in ok])))}" for b in (200, 1000, 2000)) + '; '
            + ', '.join(f"random @{b} {fmt(float(np.mean([r['rnd'][b] for r in ok])))}" for b in (200, 1000, 2000)))
    R_all = [x for p in pairs for x in load_runs(d, p)]
    if pairs == BENCH and all(audit(R_all, rule)[0] is None for rule in RULES):   # LLaMA-3: the audit was a separate rerun
        alt = f'{R}/selection_audit/{tag}'
        if os.path.isdir(alt):
            R_all = [x for p in pairs for x in load_runs(alt, p)]; say(f'(purchase audit from {alt})')
    for rule in RULES:
        w, rp = audit(R_all, rule)
        if w is not None: say(f'Purchase audit, rule {rule}: teacher label wrong on {w:.1%} of purchases; {rp:.1%} replace a wrong pseudo-label.')
    say()
    return rows


def labelonly_curves(d, pairs):
    out = {}
    for pair in pairs:
        per = []
        for s in (42, 43, 44):
            f = f'{d}/{pair}_s{s}.json'
            if not os.path.exists(f): continue
            runs = json.load(open(f))['runs']; a = [k for k in runs if runs[k].get('criterion') == 'random']
            if a: per.append({x['n_labeled']: x['auc'] for x in runs[a[0]]['rounds']})
        if per: out[pair] = {b: float(np.mean([p[b] for p in per if b in p])) for b in sorted(per[0])}
    return out


def main():
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    say('# Camera-ready results summary (generated by src/6_analysis/results_summary.py)')
    say()
    say('The hybrid results in this summary start from LLM distillation. '
        '"Best rule" compares JSD, random, and teacher-entropy acquisition at each budget.')
    say()
    say('## Part 1 — weaker teachers, six benchmark transfers'); say()
    lo = labelonly_curves(f'{R}/label_only/round_by_round', BENCH)
    if lo: say('Label-only (random) mean: ' + ', '.join(f'@{b} {fmt(float(np.mean([lo[p][b] for p in lo])))}' for b in (200, 1000, 2000))); say()
    for name, tag, d in TEACHERS: summarize(name, tag, d, BENCH, lo)
    say('## Part 2 — ToxiGen targets (Dolma-clean split: pool 8,012, test 880)'); say()
    tox = [f'{s}_to_toxigen' for s in ('davidson', 'hateval', 'hatexplain')]
    lo_t = labelonly_curves(f'{R}/toxigen/labelonly', tox)
    if lo_t:
        for p in tox:
            if p in lo_t: say(f'Label-only (random) {p}: ' + ', '.join(f'@{b} {fmt(lo_t[p].get(b))}' for b in (200, 1000, 2000)))
        say()
    for name, tag, _ in TEACHERS:
        summarize(f'{name} -> ToxiGen', tag, f'{R}/toxigen/{tag}', tox, lo_t)
    open(OUT_MD, 'w').write('\n'.join(lines) + '\n'); print(f'wrote {OUT_MD}')


if __name__ == '__main__':
    main()
