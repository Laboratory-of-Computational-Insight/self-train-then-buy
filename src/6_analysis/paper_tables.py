#!/usr/bin/env python3
"""LaTeX tables for the camera-ready (commitments A11 weaker teachers, A12 ToxiGen), generated from the result files
so that every printed number traces to a JSON. Same definitions and data as src/6_analysis/results_summary.py
(imported): 3-seed means; reference R = best zero-label policy per transfer; B× on the 200-label grid; "random" =
the fixed rule. After LLM distillation, "best rule" takes the highest AUC per budget across JSD, random, and teacher entropy.

  python3 src/6_analysis/paper_tables.py
Output: tables/generated/{tab_teachers,tab_toxigen,tab_app_teachers,tab_app_toxigen}.tex
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import results_summary as S

OUT = 'tables/generated'
NAMES = {'llama3raw': 'LLaMA-3-8B-Instruct', 'olmo7biraw': 'OLMo-7B-0724-Instruct', 'olmo1biraw': 'OLMo-1B-0724-Instruct'}
BRIEF = {'llama3raw': 'LLaMA-3', 'olmo7biraw': 'OLMo-7B-I', 'olmo1biraw': 'OLMo-1B-I'}
SHORT = {'davidson': 'Davidson', 'hateval': 'HatEval', 'hatexplain': 'HateXplain', 'toxigen': 'ToxiGen'}


def f3(x):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.3f}'.replace('0.', '.', 1)


def rng(v):
    v = [x for x in v if x is not None]
    return '--' if not v else (f'{min(v):,}' if min(v) == max(v) else f'{min(v):,}--{max(v):,}')


def bx(b):
    return '>2,000' if b is None else f'{b:,}'


def pair_name(p):
    s, t = p.split('_to_'); return f'{SHORT[s]} \\(\\rightarrow\\) {SHORT[t]}'


def rows_for(tag, d, pairs, lo):
    S.lines.clear()
    return [r for r in S.summarize(tag, tag, d, pairs, lo) if not r.get('missing')]


def wrong_rate(rows):
    return float(np.mean([1 - r['pacc'] for r in rows if r['pacc'] is not None])) * 100


def main():
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); os.makedirs(OUT, exist_ok=True)
    lo = S.labelonly_curves(f'{S.R}/label_only/round_by_round', S.BENCH)
    T = {tag: rows_for(tag, d, S.BENCH, lo) for _, tag, d in S.TEACHERS}
    tox = [f'{s}_to_toxigen' for s in ('davidson', 'hateval', 'hatexplain')]
    lo_t = S.labelonly_curves(f'{S.R}/toxigen/labelonly', tox)
    TX = {tag: rows_for(tag, f'{S.R}/toxigen/{tag}', tox, lo_t) for _, tag, _ in S.TEACHERS}

    # ---- main: weaker teachers (means over the six benchmark transfers) ----
    m = lambda rows, k: float(np.mean([r[k] for r in rows]))
    mb = lambda rows, key, b: float(np.mean([r[key][b] for r in rows]))
    L = [r'\begin{table*}[t]', r'\centering', r'\small', r'\begin{tabular}{lcccccccc}', r'\toprule',
         r'& \multicolumn{3}{c}{Zero human labels} & \multicolumn{4}{c}{Hybrid, random purchases} & \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-8}',
         r'Teacher & Raw teacher & Wrong pseudo-labels & \(R\) & @200 & @1,000 & @2,000 & \(B_{\times}\) & Best rule @2,000 \\',
         r'\midrule']
    for tag in ('llama3raw', 'olmo7biraw', 'olmo1biraw'):
        rows = T[tag]
        L.append(f"{NAMES[tag]} & {f3(m(rows, 'raw'))} & {wrong_rate(rows):.0f}\\% & {f3(m(rows, 'ref'))} & "
                 f"{f3(mb(rows, 'rnd', 200))} & {f3(mb(rows, 'rnd', 1000))} & {f3(mb(rows, 'rnd', 2000))} & "
                 f"{rng([r['bx_rnd'] for r in rows])} & {f3(mb(rows, 'env', 2000))} \\\\")
    lom = {b: float(np.mean([lo[p][b] for p in lo])) for b in (200, 1000, 2000)}
    L += [r'\midrule',
          f"No teacher (label-only) & -- & -- & -- & {f3(lom[200])} & {f3(lom[1000])} & {f3(lom[2000])} & -- & -- \\\\",
          r'\bottomrule', r'\end{tabular}',
          r'\caption{Teacher capability. Means over the six benchmark transfers (three seeds each). '
          r"\emph{Raw teacher}: the teacher's ten-prompt score on the target test set. "
          r'\emph{Wrong pseudo-labels}: share of confidence-filtered pool examples (\(c_q(x)\geq0.85\)) whose teacher '
          r'label is wrong, averaged over the three targets (gold labels used post hoc only). \(R\): best '
          r'zero-human-label policy per transfer. Hybrid and label-only columns: AUC after the given number of purchased '
          r'labels. \(B_{\times}\): range over transfers of the crossover budget with random purchases. '
          r'All hybrid arms start from LLM distillation. \emph{Best rule} takes the highest AUC per transfer over JSD, '
          r'random, and teacher-entropy purchases, chosen after seeing the results.}', r'\label{tab:teachers}', r'\end{table*}']
    open(f'{OUT}/tab_teachers.tex', 'w').write('\n'.join(L) + '\n')

    # ---- main: ToxiGen (per teacher, mean over the three sources) ----
    L = [r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
         r'\begin{tabular}{lccccc}', r'\toprule',
         r'& & & \multicolumn{2}{c}{Hybrid @2,000} & Label-only \\', r'\cmidrule(lr){4-5}',
         r'Teacher & Raw & Distill & Random & Best rule & @2,000 \\', r'\midrule']
    for tag in ('llama3raw', 'olmo7biraw', 'olmo1biraw'):
        rows = TX[tag]; mean = lambda v: float(np.mean(v))
        L.append(f"{BRIEF[tag]} & {f3(rows[0]['raw'])} & {f3(mean([r['dist'] for r in rows]))} & "
                 f"{f3(mean([r['rnd'][2000] for r in rows]))} & {f3(mean([r['env'][2000] for r in rows]))} & "
                 f"{f3(mean([lo_t[r['pair']][2000] for r in rows]))} \\\\")
    L += [r'\bottomrule', r'\end{tabular}',
          r'\caption{ToxiGen target, Dolma-clean split (pool 8,012, test 880 texts). Means over the three source '
          r'datasets and three seeds (per source: Table~\ref{tab:app-toxigen}). Hybrid: distillation, then purchases '
          r'with the random rule or the best of three rules (chosen after seeing the results).}',
          r'\label{tab:toxigen}', r'\end{table}']
    open(f'{OUT}/tab_toxigen.tex', 'w').write('\n'.join(L) + '\n')

    # ---- appendix: per transfer, OLMo teachers ----
    L = [r'\begin{table*}[t]', r'\centering', r'\small', r'\begin{tabular}{llcccccccc}', r'\toprule',
         r'Teacher & Transfer & Source & Raw & Agree.\ ST & Distill & \(R\) & \(B_{\times}\) best & \(B_{\times}\) random & Best @2,000 \\',
         r'\midrule']
    for tag in ('olmo7biraw', 'olmo1biraw'):
        for i, r in enumerate(T[tag]):
            L.append(f"{NAMES[tag] if i == 0 else ''} & {pair_name(r['pair'])} & {f3(r['src'])} & {f3(r['raw'])} & "
                     f"{f3(r['agr'])} & {f3(r['dist'])} & {f3(r['ref'])} & {bx(r['bx_env'])} & "
                     f"{bx(r['bx_rnd'])} & {f3(r['env'].get(2000))} \\\\")
        L.append(r'\midrule' if tag == 'olmo7biraw' else r'\bottomrule')
    L += [r'\end{tabular}', r'\caption{Weaker teachers, per transfer (three seeds). Columns as in '
          r'Tables~\ref{tab:free-results} and~\ref{tab:crossover-results}.}', r'\label{tab:app-teachers}', r'\end{table*}']
    open(f'{OUT}/tab_app_teachers.tex', 'w').write('\n'.join(L) + '\n')

    # ---- appendix: ToxiGen per source x teacher ----
    L = [r'\begin{table*}[t]', r'\centering', r'\small', r'\begin{tabular}{llcccccccc}', r'\toprule',
         r'Teacher & Source & Source BERT & Raw & Agree.\ ST & Distill & \(R\) & Hybrid @2,000 & Best @2,000 & Label-only @2,000 \\',
         r'\midrule']
    for tag in ('llama3raw', 'olmo7biraw', 'olmo1biraw'):
        for i, r in enumerate(TX[tag]):
            L.append(f"{NAMES[tag] if i == 0 else ''} & {SHORT[r['pair'].split('_to_')[0]]} & {f3(r['src'])} & "
                     f"{f3(r['raw'])} & {f3(r['agr'])} & {f3(r['dist'])} & {f3(r['ref'])} & {f3(r['rnd'][2000])} & "
                     f"{f3(r['env'].get(2000))} & {f3(lo_t[r['pair']][2000])} \\\\")
        L.append(r'\midrule' if tag != 'olmo1biraw' else r'\bottomrule')
    L += [r'\end{tabular}', r'\caption{ToxiGen target (Dolma-clean split), per source and teacher (three seeds).}',
          r'\label{tab:app-toxigen}', r'\end{table*}']
    open(f'{OUT}/tab_app_toxigen.tex', 'w').write('\n'.join(L) + '\n')
    print(f'wrote 4 tables to {OUT}/')
    final_layout(T, TX)
    table5_olmo()


# ---- Gal, 14 Nov (second layout): Tables 3 and 4 stay exactly as submitted; the new results are added underneath, in the
# same table, as two compact parts with the teachers side by side: (b) OLMo-7B / OLMo-1B on the six transfers, (c) the
# Dolma-clean ToxiGen target for all three teachers. Same definitions as merged_blocks(); the parts are wrapped whole in
# one \crprop by the paper, so the cells carry no markup here. \crfit (paper preamble) shrinks a part only if too wide.
def parts(T, TX):
    from scipy import stats
    dirs = dict((tag, d) for _, tag, d in S.TEACHERS)
    tdir = lambda tag, tox: f'{S.R}/toxigen/{tag}' if tox else dirs[tag]
    SRC = {'davidson': 'Davidson', 'hateval': 'HatEval', 'hatexplain': 'HateXplain'}

    def info(tag, tox):
        rows = (TX if tox else T)[tag]; d = tdir(tag, tox)
        p = holm([stats.ttest_1samp([x['pure_st']['llama_conf']['traj'][-1]['auc'] for x in S.load_runs(d, r['pair'])], r['raw']).pvalue for r in rows])
        return {r['pair']: dict(r, p=p[i]) for i, r in enumerate(rows)}

    def t3cells(r):                                       # Raw, Agree. ST, Distill; bold = best of the three; * as in part (a)
        v = {'raw': r['raw'], 'agr': r['agr'], 'dist': r['dist']}; best = max(v, key=v.get)
        star = max(('raw', 'dist'), key=lambda c: v[c]) if r['p'] < .05 else None
        out = []
        for k in ('raw', 'agr', 'dist'):
            s = f'\\textbf{{{f3(v[k])}}}' if k == best else f3(v[k])
            out.append(s + ('\\(^{*}\\)' if k == star else ''))
        return out

    def t3mean(rows):
        v = {k: float(np.mean([r[k] for r in rows])) for k in ('raw', 'agr', 'dist')}; best = max(v, key=v.get)
        return [f'\\textbf{{{f3(v[k])}}}' if k == best else f3(v[k]) for k in ('raw', 'agr', 'dist')]

    def t4cells(r, with_bx):
        h = r['env'][2000]; gain = round(h, 3) - round(r['ref'], 3); win = h > r['ref']
        g = (f'{gain:+.3f}').replace('0.', '.', 1)
        out = [f"\\underline{{{f3(r['ref'])}}}"] + ([('\\(>\\)2,000' if r['bx_env'] is None else f"{r['bx_env']:,}")] if with_bx else [])
        return out + [f'\\textbf{{{f3(h)}}}' if win else f3(h), f'\\textbf{{{g}}}' if win else g]

    def t4mean(rows, with_bx):
        R_ = float(np.mean([r['ref'] for r in rows])); h = float(np.mean([r['env'][2000] for r in rows]))
        gm = float(np.mean([round(r['env'][2000], 3) - round(r['ref'], 3) for r in rows])); win = h > R_
        g = (f'{gm:+.3f}').replace('0.', '.', 1)
        return [f'\\underline{{{f3(R_)}}}'] + (['---'] if with_bx else []) + [f'\\textbf{{{f3(h)}}}' if win else f3(h), f'\\textbf{{{g}}}' if win else g]

    olmo = ('olmo7biraw', 'olmo1biraw'); allt = ('llama3raw', 'olmo7biraw', 'olmo1biraw')
    B = {tag: info(tag, False) for tag in olmo}; X = {tag: info(tag, True) for tag in allt}
    tox_pairs = [f'{s}_to_toxigen' for s in ('davidson', 'hateval', 'hatexplain')]
    sep = '\\par\\medskip'
    # ---------------- Table 3, parts (b) and (c)
    L = [sep, '\\crfit{%', '\\begin{tabular}{lrrrrrr}', '\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAMES[t]} teacher}}' for t in olmo) + ' \\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
         'Source \\(\\rightarrow\\) target & Raw & Agree.\\ ST & Distill & Raw & Agree.\\ ST & Distill \\\\', '\\midrule']
    for gi, g in enumerate(GROUPS):
        for pair in g:
            L.append(' & '.join([pair_name(pair)] + [c for t in olmo for c in t3cells(B[t][pair])]) + ' \\\\')
        L.append('\\midrule')
    L += [' & '.join(['Mean'] + [c for t in olmo for c in t3mean(list(B[t].values()))]) + ' \\\\', '\\bottomrule', '\\end{tabular}}',
          sep, '\\crfit{%', '\\begin{tabular}{lrrrrrrrrrr}', '\\toprule',
          ' & & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAMES[t]}}}' for t in allt) + ' \\\\',
          '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}',
          'Source \\(\\rightarrow\\) ToxiGen & Source BERT & ' + ' & '.join(['Raw & Agree.\\ ST & Distill'] * 3) + ' \\\\', '\\midrule']
    for pair in tox_pairs:
        L.append(' & '.join([SRC[pair.split('_to_')[0]], f3(X['llama3raw'][pair]['src'])] + [c for t in allt for c in t3cells(X[t][pair])]) + ' \\\\')
    L += ['\\midrule', ' & '.join(['Mean', f3(float(np.mean([X['llama3raw'][p]['src'] for p in tox_pairs])))]
                                  + [c for t in allt for c in t3mean(list(X[t].values()))]) + ' \\\\', '\\bottomrule', '\\end{tabular}}']
    open(f'{OUT}/tab3_parts.tex', 'w').write('\n'.join(L) + '\n')
    # ---------------- Table 4, parts (b) and (c)
    L = [sep, '\\crfit{%', '\\begin{tabular}{lrrrrrrrr}', '\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{NAMES[t]} teacher}}' for t in olmo) + ' \\\\',
         '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
         'Source \\(\\rightarrow\\) target & ' + ' & '.join(['\\(R\\) & \\(B_{\\times}\\) & @2,000 & Gain'] * 2) + ' \\\\', '\\midrule']
    for g in GROUPS:
        for pair in g:
            L.append(' & '.join([pair_name(pair)] + [c for t in olmo for c in t4cells(B[t][pair], True)]) + ' \\\\')
        L.append('\\midrule')
    L += [' & '.join(['Mean'] + [c for t in olmo for c in t4mean(list(B[t].values()), True)]) + ' \\\\', '\\bottomrule', '\\end{tabular}}',
          sep, '\\crfit{%', '\\begin{tabular}{lrrrrrrrrr}', '\\toprule',
          ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAMES[t]}}}' for t in allt) + ' \\\\',
          '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
          'Source \\(\\rightarrow\\) ToxiGen & ' + ' & '.join(['\\(R\\) & @2,000 & Gain'] * 3) + ' \\\\', '\\midrule']
    for pair in tox_pairs:
        L.append(' & '.join([SRC[pair.split('_to_')[0]]] + [c for t in allt for c in t4cells(X[t][pair], False)]) + ' \\\\')
    L += ['\\midrule', ' & '.join(['Mean'] + [c for t in allt for c in t4mean(list(X[t].values()), False)]) + ' \\\\', '\\bottomrule', '\\end{tabular}}']
    open(f'{OUT}/tab4_parts.tex', 'w').write('\n'.join(L) + '\n')
    nobx = [p for t in allt for p, r in X[t].items() if r['bx_env'] is not None]
    print('ToxiGen transfers that cross R within 2,000 labels (must be none for the caption):', nobx or 'none')
    print(f'wrote tab3_parts.tex and tab4_parts.tex to {OUT}/')


# ---- Gal, 14 Nov: OLMo teachers and ToxiGen as extra blocks of Tables 3 (tab:free-results) and 4 (tab:crossover-results).
# Same definitions as the LLaMA-3 rows (reproduced exactly from run25/free_recovery/llama3raw): 3-seed means; BERT ST is
# teacher-independent, so it repeats the LLaMA-3 runs (not run on ToxiGen); * = raw teacher vs LLM distill, two-sided
# one-sample t-test over the three distillation seeds against the raw AUC, Holm within each block; B× on the 200-label
# grid over the arms run (LLM distill + JSD / random / teacher entropy); gain = difference of the rounded cells.
ARMN = {'jsd': 'LLM distill + JSD', 'random': 'LLM distill + random', 'llama_entropy': 'LLM distill + teacher entropy'}
REFN = {'raw teacher': 'Raw teacher', 'agreement ST': 'Agreement ST', 'source BERT': 'Source BERT'}
GROUPS = [S.BENCH[0:2], S.BENCH[2:4], S.BENCH[4:6]]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0.0] * len(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); out[i] = run
    return out


def merged_blocks(T, TX, lo_t):
    from scipy import stats
    P = lambda x: f'\\crprop{{{x}}}'
    llama_dir = dict((tag, d) for _, tag, d in S.TEACHERS)['llama3raw']
    bst, dag = {}, set()
    for pair in S.BENCH:                                   # BERT ST from the LLaMA-3 runs (it never uses the teacher)
        v = S.mean_last(S.load_runs(llama_dir, pair), 'bert_conf')[0]
        if v is None: dag.add(pair)                       # did not start: the paper prints the source score with a dagger
        bst[pair] = v
    t3, t4, notes = [], [], []

    def block(rows, d, title):
        dist_seeds = {r['pair']: [x['pure_st']['llama_conf']['traj'][-1]['auc'] for x in S.load_runs(d, r['pair'])] for r in rows}
        p_adj = holm([stats.ttest_1samp(dist_seeds[r['pair']], r['raw']).pvalue for r in rows])
        t3.append(f'\\multicolumn{{7}}{{l}}{{{P(chr(92) + "textit{" + title + "}")}}} \\\\')
        t4.append(f'\\multicolumn{{8}}{{l}}{{{P(chr(92) + "textit{" + title + "}")}}} \\\\')
        groups = GROUPS if rows[0]['pair'] in S.BENCH else [[r['pair'] for r in rows]]
        by = {r['pair']: r for r in rows}; gains = []
        for gi, g in enumerate(groups):
            for pair in g:
                r = by[pair]; k = rows.index(r)
                ref_name = REFN.get(r['ref_name'], r['ref_name'])
                b = bst.get(pair); show_b = None if b is None and pair not in dag else (r['src'] if pair in dag else b)
                cand = {'src': r['src'], 'raw': r['raw'], 'agr': r['agr'], 'dist': r['dist']}
                if pair not in dag and b is not None: cand['bst'] = b
                rank = sorted(cand, key=cand.get, reverse=True)
                star = (max(('raw', 'dist'), key=lambda c: cand[c]) if p_adj[k] < .05 else None)
                def cell(key, val):
                    s = f3(val)
                    if key == star: s += '\\(^{*}\\)'
                    if key == rank[0]: s = f'\\textbf{{{s}}}' if key != star else f'\\textbf{{{f3(val)}}}\\(^{{*}}\\)'
                    elif key == rank[1]: s = f'\\underline{{{s}}}' if key != star else f'\\underline{{{f3(val)}}}\\(^{{*}}\\)'
                    return s
                bcell = '--' if show_b is None else (f3(show_b) + ('\\(^{\\dagger}\\)' if pair in dag else ''))
                if 'bst' in cand: bcell = cell('bst', b)
                t3.append(' & '.join(P(x) for x in (pair_name(pair), cell('src', r['src']), cell('raw', r['raw']), bcell,
                                                       cell('agr', r['agr']), cell('dist', r['dist']),
                                                       f"{ref_name} ({f3(r['ref'])})")) + ' \\\\')
                h = r['env'][2000]; gain = round(h, 3) - round(r['ref'], 3); gains.append(gain)
                c = S.curves(S.load_runs(d, pair)); arm = max(c, key=lambda a: c[a][0][2000])
                bxr = S.cross(r['env'], r['raw']); bxR = r['bx_env']
                for bx, ref in ((bxr, r['raw']), (bxR, r['ref'])):
                    if bx is not None and r['env'][bx] - ref < 0.001: notes.append(f"{title}: {pair} at {bx} (+{r['env'][bx] - ref:.4f})")
                fmtb = lambda v: '\\(>\\)2,000' if v is None else f'{v:,}'
                win = h > r['ref']
                t4.append(' & '.join(P(x) for x in (pair_name(pair), ref_name, f"\\underline{{{f3(r['ref'])}}}",
                                                       fmtb(bxr), fmtb(bxR), (f'\\textbf{{{f3(h)}}}' if win else f3(h)),
                                                       (f'\\textbf{{{gain:+.3f}}}' if win else f'{gain:+.3f}').replace('0.', '.', 1),
                                                       ARMN[arm])) + ' \\\\')
            t3.append('\\midrule'); t4.append('\\midrule')
        mean = lambda key: float(np.mean([r[key] for r in rows]))
        bm = [(r['src'] if r['pair'] in dag else bst[r['pair']]) for r in rows] if rows[0]['pair'] in S.BENCH else None
        singles = {'raw': mean('raw'), 'agr': mean('agr'), 'dist': mean('dist'), 'src': mean('src')}
        best1 = max(singles, key=singles.get)
        u = lambda key: f'\\underline{{{f3(singles[key])}}}' if key == best1 else f3(singles[key])
        t3.append(' & '.join(P(x) for x in ('Mean', u('src'), u('raw'), '--' if bm is None else f3(float(np.mean(bm))),
                                               u('agr'), u('dist'), f"Pairwise best ({f3(mean('ref'))})")) + ' \\\\')
        hm, gm = float(np.mean([r['env'][2000] for r in rows])), float(np.mean(gains)); win = hm > mean('ref')
        t4.append(' & '.join(P(x) for x in ('Mean', 'Pairwise best', f"\\underline{{{f3(mean('ref'))}}}", '---', '---',
                                               (f'\\textbf{{{f3(hm)}}}' if win else f3(hm)),
                                               (f'\\textbf{{{gm:+.3f}}}' if win else f'{gm:+.3f}').replace('0.', '.', 1), '---')) + ' \\\\')
        return [(r['pair'], p_adj[i]) for i, r in enumerate(rows)]

    sig = {}
    for tag in ('olmo7biraw', 'olmo1biraw'):
        sig[tag] = block(T[tag], dict((t, d) for _, t, d in S.TEACHERS)[tag], f'{NAMES[tag]} teacher')
        t3.append('\\midrule'); t4.append('\\midrule')
    for tag in ('llama3raw', 'olmo7biraw', 'olmo1biraw'):
        sig['tox_' + tag] = block(TX[tag], f'{S.R}/toxigen/{tag}', f'ToxiGen target (Dolma-clean), {NAMES[tag]} teacher')
        t3.append('\\midrule'); t4.append('\\midrule')
    for t in (t3, t4):                                   # collapse doubled rules, drop the trailing one
        out = []
        for x in t:
            if not (x == '\\midrule' and out and out[-1] == '\\midrule'): out.append(x)
        while out and out[-1] == '\\midrule': out.pop()
        t[:] = out
    open(f'{OUT}/tab3_blocks.tex', 'w').write('\n'.join(t3) + '\n')
    open(f'{OUT}/tab4_blocks.tex', 'w').write('\n'.join(t4) + '\n')
    # validation: the same test on the LLaMA-3 rows must reproduce the paper's six stars
    rows = T['llama3raw']; ld = llama_dir
    p_llama = holm([stats.ttest_1samp([x['pure_st']['llama_conf']['traj'][-1]['auc'] for x in S.load_runs(ld, r['pair'])], r['raw']).pvalue for r in rows])
    print('LLaMA-3 block, Holm p (paper: all six significant):', [f'{p:.4f}' for p in p_llama])
    for k, v in sig.items(): print(f'{k}: Holm p raw vs distill:', ', '.join(f'{p.split("_to_")[0]}->{p.split("_to_")[1]} {q:.3f}' for p, q in v))
    print('crossings that clear the reference by < 0.001:', notes or 'none')
    for tag in ('llama3raw', 'olmo7biraw', 'olmo1biraw'):
        rnd = float(np.mean([r['rnd'][2000] for r in TX[tag]])); lom = float(np.mean([lo_t[r['pair']][2000] for r in TX[tag]]))
        print(f'ToxiGen {tag}: hybrid random @2,000 {rnd:.4f}, label-only @2,000 {lom:.4f}, difference {rnd - lom:+.4f}')
    print(f'wrote tab3_blocks.tex and tab4_blocks.tex to {OUT}/')



# ---- Dan & Tal, 21 Nov: one form for Tables 3 and 4, as in the submission. The OLMo teachers become extra row blocks
# with the original columns (no new notation); ToxiGen moves to the appendix as two tables in the same two forms.
# Same definitions as above (LLaMA-3 rows reproduce the submission exactly).
def block_rows(rows, d, title, wrap, raw_name, ent_name, bst, dag):
    from scipy import stats
    dist_seeds = {r['pair']: [x['pure_st']['llama_conf']['traj'][-1]['auc'] for x in S.load_runs(d, r['pair'])] for r in rows}
    p_adj = holm([stats.ttest_1samp(dist_seeds[r['pair']], r['raw']).pvalue for r in rows])
    refn = {**REFN, 'raw teacher': raw_name}
    armn = {'jsd': 'LLM distill + JSD', 'random': 'LLM distill + random', 'llama_entropy': 'LLM distill + ' + ent_name + ' entropy'}
    head = '\\textit{' + title + '}'
    t3 = ['\\multicolumn{7}{l}{' + wrap(head) + '} \\\\']; t4 = ['\\multicolumn{8}{l}{' + wrap(head) + '} \\\\']
    groups = GROUPS if rows[0]['pair'] in S.BENCH else [[r['pair'] for r in rows]]
    by = {r['pair']: r for r in rows}; gains = []; notes = []
    star_ = '\\(^{*}\\)'
    for g in groups:
        for pair in g:
            r = by[pair]; k = rows.index(r); b = bst.get(pair)
            ref_name = refn.get(r['ref_name'], r['ref_name'])
            cand = {'src': r['src'], 'raw': r['raw'], 'agr': r['agr'], 'dist': r['dist']}
            if pair not in dag and b is not None: cand['bst'] = b
            rank = sorted(cand, key=cand.get, reverse=True)
            star = max(('raw', 'dist'), key=lambda c: cand[c]) if p_adj[k] < .05 else None
            def cell(key, val):
                s = f3(val)
                if key == rank[0]: s = '\\textbf{' + s + '}'
                elif key == rank[1]: s = '\\underline{' + s + '}'
                return s + (star_ if key == star else '')
            if 'bst' in cand: bcell = cell('bst', b)
            elif pair in dag: bcell = f3(r['src']) + '\\(^{\\dagger}\\)'
            else: bcell = '--'
            t3.append(' & '.join(wrap(x) for x in (pair_name(pair), cell('src', r['src']), cell('raw', r['raw']), bcell,
                                                   cell('agr', r['agr']), cell('dist', r['dist']),
                                                   f"{ref_name} ({f3(r['ref'])})")) + ' \\\\')
            h = r['env'][2000]; gain = round(h, 3) - round(r['ref'], 3); gains.append(gain)
            c = S.curves(S.load_runs(d, pair)); arm = max(c, key=lambda a: c[a][0][2000])
            bxr = S.cross(r['env'], r['raw']); bxR = r['bx_env']
            for bx, ref in ((bxr, r['raw']), (bxR, r['ref'])):
                if bx is not None and r['env'][bx] - ref < 0.001: notes.append(f'{title}: {pair} at {bx}')
            fb = lambda v: '\\(>\\)2,000' if v is None else f'{v:,}'
            win = h > r['ref']; gs = f'{gain:+.3f}'.replace('0.', '.', 1)
            t4.append(' & '.join(wrap(x) for x in (pair_name(pair), ref_name, '\\underline{' + f3(r['ref']) + '}',
                                                   fb(bxr), fb(bxR), ('\\textbf{' + f3(h) + '}') if win else f3(h),
                                                   ('\\textbf{' + gs + '}') if win else gs, armn[arm])) + ' \\\\')
        t3.append('\\midrule'); t4.append('\\midrule')
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    singles = {'src': mean('src'), 'raw': mean('raw'), 'agr': mean('agr'), 'dist': mean('dist')}; best1 = max(singles, key=singles.get)
    u = lambda key: ('\\underline{' + f3(singles[key]) + '}') if key == best1 else f3(singles[key])
    bm = f3(float(np.mean([(r['src'] if r['pair'] in dag else bst[r['pair']]) for r in rows]))) if rows[0]['pair'] in S.BENCH else '--'
    t3.append(' & '.join(wrap(x) for x in ('Mean', u('src'), u('raw'), bm, u('agr'), u('dist'), f"Pairwise best ({f3(mean('ref'))})")) + ' \\\\')
    hm = float(np.mean([r['env'][2000] for r in rows])); gm = float(np.mean(gains)); win = hm > mean('ref')
    gs = f'{gm:+.3f}'.replace('0.', '.', 1)
    t4.append(' & '.join(wrap(x) for x in ('Mean', 'Pairwise best', '\\underline{' + f3(mean('ref')) + '}', '---', '---',
                                           ('\\textbf{' + f3(hm) + '}') if win else f3(hm), ('\\textbf{' + gs + '}') if win else gs, '---')) + ' \\\\')
    return t3, t4, notes, [q for q in p_adj]


def final_layout(T, TX):
    dirs = dict((tag, d) for _, tag, d in S.TEACHERS)
    bst, dag = {}, set()
    for pair in S.BENCH:
        v = S.mean_last(S.load_runs(dirs['llama3raw'], pair), 'bert_conf')[0]
        if v is None: dag.add(pair)
        bst[pair] = v
    green = lambda x: '\\crupd{' + x + '}'; plain = lambda x: x
    t3, t4, notes = [], [], []
    for tag in ('olmo7biraw', 'olmo1biraw'):
        a, b, n, p = block_rows(T[tag], dirs[tag], NAMES[tag] + ' teacher', green, 'Raw OLMo', 'OLMo', bst, dag)
        t3 += ['\\midrule'] + a; t4 += ['\\midrule'] + b; notes += n
        print(tag, 'Holm p raw vs distill:', [round(x, 3) for x in p])
    open(f'{OUT}/tab3_olmo_rows.tex', 'w').write('\n'.join(t3) + '\n'); open(f'{OUT}/tab4_olmo_rows.tex', 'w').write('\n'.join(t4) + '\n')
    z3, z4 = [], []
    for i, tag in enumerate(('llama3raw', 'olmo7biraw', 'olmo1biraw')):
        raw = 'Raw LLaMA' if tag == 'llama3raw' else 'Raw OLMo'; ent = 'LLaMA' if tag == 'llama3raw' else 'OLMo'
        a, b, n, p = block_rows(TX[tag], f'{S.R}/toxigen/{tag}', NAMES[tag] + ' teacher', plain, raw, ent, bst, dag)
        z3 += (['\\midrule'] if i else []) + a; z4 += (['\\midrule'] if i else []) + b
    for t in (t3, t4, z3, z4):
        assert not any(x == '\\midrule' and y == '\\midrule' for x, y in zip(t, t[1:])), 'doubled rule'
    H3 = ('Source \\(\\rightarrow\\) target & Source BERT & Raw teacher & BERT ST & Agreement ST & LLM distill & Best zero-label policy \\\\')
    H4 = ('Source \\(\\rightarrow\\) target & Best zero-label & AUC & Raw teacher \\(B_{\\times}\\) & Best-free \\(B_{\\times}\\) & '
          'Hybrid @2,000 & Gain @2,000 & Best @2,000 arm \\\\')
    def table(env_cols, head, body, cap, lab):
        return ['\\begin{table*}[t]', '\\crupd{%', '\\centering', '\\small', '\\resizebox{\\textwidth}{!}{%',
                '\\begin{tabular}{' + env_cols + '}', '\\toprule', head, '\\midrule'] + body + \
               ['\\bottomrule', '\\end{tabular}}', '\\caption{' + cap + '}', '\\label{' + lab + '}}', '\\end{table*}']
    cap3 = ('Zero-human-label results on the ToxiGen target (decontaminated split; columns as in Table~\\ref{tab:free-results}). '
            'BERT ST was not run on ToxiGen. The best zero-label policy here also includes the source BERT, which is best '
            'only with OLMo-1B.')
    cap4 = ('Paid adaptation on the ToxiGen target (columns as in Table~\\ref{tab:crossover-results}). The hybrid arms are LLM '
            'distillation followed by JSD, random, or teacher-entropy purchases. \\(>\\)2,000: not reached within 2,000 labels.')
    open(f'{OUT}/tab_app_tox_zero.tex', 'w').write('\n'.join(table('lrrrrrl', H3, z3, cap3, 'tab:app-tox-zero')) + '\n')
    open(f'{OUT}/tab_app_tox_paid.tex', 'w').write('\n'.join(table('llrrrrrr', H4, z4, cap4, 'tab:app-tox-paid')) + '\n')
    print('near-ties (< 0.001) in the OLMo blocks:', sorted(set(notes)) or 'none')
    print(f'wrote tab3_olmo_rows, tab4_olmo_rows, tab_app_tox_zero, tab_app_tox_paid to {OUT}/')


# ---- Gal, 21 Nov: OLMo columns for Table 5 (tab:paid-results): mean over the six transfers at 2,000 labels, per rule run
# for the OLMo teachers (random, JSD = committee, teacher entropy) and the best of the three. Same runs as Tables 3-4.
def table5_olmo():
    import json
    dirs = dict((tag, d) for _, tag, d in S.TEACHERS); out = {}
    for tag in ('olmo7biraw', 'olmo1biraw'):
        cur = {p: S.curves(S.load_runs(dirs[tag], p)) for p in S.BENCH}
        m = {rule: float(np.mean([cur[p][rule][0][2000] for p in S.BENCH])) for rule in ('random', 'jsd', 'llama_entropy')}
        m['best'] = float(np.mean([max(cur[p][r][0][2000] for r in ('random', 'jsd', 'llama_entropy')) for p in S.BENCH]))
        out[tag] = {k: f3(v) for k, v in m.items()}
    lo = S.labelonly_curves(f'{S.R}/label_only/round_by_round', S.BENCH)              # label-only (random), teacher-independent
    out['labelonly'] = {str(b): f3(float(np.mean([lo[p][b] for p in S.BENCH]))) for b in (200, 1000, 2000)}
    json.dump(out, open(f'{OUT}/tab5_olmo.json', 'w'), indent=1); print('Table 5 OLMo cells:', out)


if __name__ == '__main__':
    main()
