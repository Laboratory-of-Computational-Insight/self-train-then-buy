#!/usr/bin/env python3
"""Is the exact search of D1 (camera_ready/10_METHODOLOGY.md, E4b) enough? Three extra checks on the same
post-training data and the same eight target sets (src/5_contamination/posttraining_overlap.py):
  R1  normalised matching: Unicode NFKC, lower case, apostrophes dropped (don't -> dont), all other punctuation
      removed, whitespace collapsed; then the same rule (whole text under 13 words, or any 13-word window).
      Catches copies that differ in case, punctuation, quotes, emoji or spacing.
  R2  partial overlap (PaLM rule, Chowdhery et al. 2022): contaminated if >= 70 % of the text's normalised 8-word
      windows occur in the corpus (also reported at >= 50 %). Catches copies with a few words changed. Texts under
      8 normalised words are covered by R1 only.
  R3  dataset level: any mention of "toxigen" (case-insensitive) in any text field or source label, i.e. ToxiGen
      present as a task in some other form.
Exact local search with word-by-word confirmation of every hash hit, as in the D1 script.

  python3 -I src/5_contamination/posttraining_overlap_robustness.py --data <local-path>
Output: data/full/contamination/posttraining/robustness_summary.csv, robustness_<target>.csv,
        robustness_toxigen_mentions.txt
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import argparse, glob, json, os, re, sys, time, unicodedata
import numpy as np, pandas as pd
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import posttraining_overlap as P

_PUNCT = re.compile(r'[^\w\s]')


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).lower().replace('’', '').replace("'", '')
    return _PUNCT.sub(' ', s).split()


def toxigen_mentions(folder, cap=20):
    """R3: every text field / source label that mentions 'toxigen'."""
    hits, n = [], 0
    for path in sorted(glob.glob(f'{folder}/**/*.jsonl', recursive=True)):
        with open(path) as f:
            for k, line in enumerate(f):
                if 'toxigen' in line.lower():
                    n += 1; i = line.lower().find('toxigen')
                    if len(hits) < cap:
                        hits.append(f'{os.path.basename(path)}#{k}: ...{line[max(0, i - 150): i + 150]!r}...')
    for path in sorted(glob.glob(f'{folder}/**/*.parquet', recursive=True)):
        pf = pq.ParquetFile(path); k = 0
        for batch in pf.iter_batches(batch_size=2000):
            for r in batch.to_pylist():
                s = json.dumps(r, ensure_ascii=False)
                if 'toxigen' in s.lower():
                    n += 1; i = s.lower().find('toxigen')
                    if len(hits) < cap:
                        hits.append(f'{os.path.basename(path)}#{k}: ...{s[max(0, i - 150): i + 150]!r}...')
                k += 1
    return n, hits


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); os.makedirs(P.OUT, exist_ok=True)
    T = P.targets(); texts = sorted({str(x).strip() for df in T.values() for x in df.data})
    res, mentions = {}, []
    for name, sub in P.CORPORA.items():
        folder = f'{a.data}/{sub}'; t0 = time.time()
        Q = P.Queries(texts, tok=norm); docs, meta, cw = [], [], 0
        for words, lab in P.documents(folder, tok=norm):
            docs.append(words); meta.append(lab); cw += len(words)
            if cw >= P.CHUNK_WORDS:
                Q.scan(docs, meta); docs, meta, cw = [], [], 0
        if docs:
            Q.scan(docs, meta)
        res[name] = {t: Q.flags(t) for t in texts}
        n, hits = toxigen_mentions(folder)
        mentions.append(f'== {name}: {n} rows/fields mention "toxigen"'); mentions.extend(hits)
        print(f'[{name}] normalised scan + toxigen mentions ({n}) in {time.time() - t0:.0f}s', flush=True)
    dmap = {}
    for nm in ('toxigen_test', 'toxigen_pool'):
        f = pd.read_csv(f'{P.DOLMA}/{nm}.csv'); dmap.update(zip(f.data.astype(str).str.strip(), (f.exact > 0) | f.frag13.astype(bool)))
    rows = []
    for tname, df in T.items():
        out = df.copy(); key = df.data.astype(str).str.strip()
        subsets = {'all': np.ones(len(df), bool)}
        if tname.startswith('toxigen'):
            subsets['dolma_clean'] = ~key.map(dmap).astype(bool).values
        for name in P.CORPORA:
            fl = pd.DataFrame([res[name][k] for k in key])
            r1 = fl.flag.values; f8 = fl.frac8.values
            r2_70 = np.where(np.isnan(f8), r1, f8 >= 0.7); r2_50 = np.where(np.isnan(f8), r1, f8 >= 0.5)
            out[f'{name}__R1'] = r1; out[f'{name}__frac8'] = f8; out[f'{name}__source'] = fl.source.values
            for sname, m in subsets.items():
                rows.append(dict(target=tname, subset=sname, corpus=name, n=int(m.sum()), R1_flagged=int(r1[m].sum()),
                                 R2_70=int(r2_70[m].sum()), R2_50=int(r2_50[m].sum()),
                                 frac8_max=float(np.nanmax(f8[m])) if np.isfinite(f8[m]).any() else np.nan))
        out.to_csv(f'{P.OUT}/robustness_{tname}.csv', index=False)
    s = pd.DataFrame(rows); s.to_csv(f'{P.OUT}/robustness_summary.csv', index=False)
    open(f'{P.OUT}/robustness_toxigen_mentions.txt', 'w').write('\n'.join(mentions) + '\n')
    pd.set_option('display.width', 250); print(s.to_string(index=False)); print('\n'.join(mentions))


if __name__ == '__main__':
    main()
