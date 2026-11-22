#!/usr/bin/env python3
"""D1 (camera_ready/10_METHODOLOGY.md, search E4b): are the target texts in the OLMo-Instruct teachers'
POST-training data? The Dolma search (E4a) covers pretraining only. Per the model cards (checked 14 Nov 2026):
  OLMo-7B-0724-Instruct: SFT allenai/tulu-v2-sft-mixture-olmo-4096 + DPO allenai/ultrafeedback_binarized_cleaned
  OLMo-1B-0724-Instruct: SFT the same Tulu 2 mix            + DPO argilla/ultrafeedback-binarized-preferences-cleaned
Same targets and same rule as src/5_contamination/dolma_overlap.py: a text is flagged if the whole text (texts under 13
words) or any 13 consecutive words occur in a corpus document; 8 words as sensitivity. Words are
whitespace-separated and case-sensitive. Exact local search: corpus n-grams are hashed (64-bit) and every hash hit
is confirmed word by word, so a flag is never a hash collision. Every text field is one document (n-grams never
cross fields): Tulu message contents; UltraFeedback prompt and every chosen / rejected / messages content; all splits.

  python3 -I src/5_contamination/posttraining_overlap.py --data <local-path>
      (downloaded copies; each corpus folder has REVISION.txt with the dataset revision)
Output: data/full/contamination/posttraining/<target>.csv (one flag set per corpus) + summary.csv
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
import pyarrow.parquet as pq

OUT = 'data/full/contamination/posttraining'
DOLMA = 'data/full/contamination/dolma'
P = np.uint64(0x9E3779B97F4A7C15)          # odd 64-bit multiplier; arithmetic wraps mod 2**64
MASK = (1 << 64) - 1
CORPORA = {'tulu2_sft': 'tulu_v2_olmo4096', 'ultrafeedback_allenai': 'ultrafeedback_allenai',
           'ultrafeedback_argilla': 'ultrafeedback_argilla'}
CHUNK_WORDS = 4_000_000


def targets():
    """The same eight target sets as src/5_contamination/dolma_overlap.py."""
    tg = pd.read_csv('data/full/toxigen_annotated.csv')
    t = {'toxigen_test': tg[tg.split == 'test'], 'toxigen_pool': tg[tg.split == 'train']}
    for ds in ['davidson', 'hatexplain']:
        d = pd.read_csv(f'data/full/log_2_llama3_{ds}_labeled.csv')
        t[f'{ds}_test'], t[f'{ds}_pool'] = d[d.split == 'test'], d[d.split == 'val']
    for sp, nm in [('test', 'hateval_test'), ('val', 'hateval_pool')]:
        t[nm] = pd.read_csv(f'data/full/hateval_llama3raw_run_run_{sp}.csv').assign(split=sp)
    return {k: v[['data', 'split']].reset_index(drop=True) for k, v in t.items()}


def qhash(ids):
    h = 0
    for i in ids:
        h = (h * int(P) + i) & MASK
    return h


class Queries:
    """Query units: whole texts under 13 words, and every 13- and 8-word window of the texts."""
    def __init__(self, texts, tok=None):
        self.tok = tok or (lambda s: str(s).strip().split())   # default = whitespace words (the D1 run)
        self.vocab = {}
        self.units = {}                          # n -> {hash: [unit tuples]}
        for t in texts:
            w = self.tok(t)
            if not w:
                continue
            ids = [self.vocab.setdefault(x, len(self.vocab) + 2) for x in w]   # 0 = unknown word, 1 = separator
            if len(w) < 13:
                self._add(tuple(w), ids)
            for n in (13, 8):
                for i in range(len(w) - n + 1):
                    self._add(tuple(w[i:i + n]), ids[i:i + n])
        self.found = {}                          # unit tuple -> where it was first found
        self.active = {n: np.array(sorted(d), dtype=np.uint64) for n, d in self.units.items()}

    def _add(self, unit, ids):
        lst = self.units.setdefault(len(unit), {}).setdefault(qhash(ids), [])
        if unit not in lst:
            lst.append(unit)

    def scan(self, docs, meta):
        """docs: list of word lists; meta: parallel list of source labels."""
        W, ids, starts = [], [], []
        for d in docs:
            starts.append(len(W)); W.extend(d); W.append(None)
            ids.extend(self.vocab.get(x, 0) for x in d); ids.append(1)
        ids = np.asarray(ids, dtype=np.uint64); starts = np.asarray(starts); L = len(ids)
        H = ids.copy()
        for n in range(1, 14):
            if n > 1:
                H = H[:L - n + 1] * P + ids[n - 1:]
            A = self.active.get(n)
            if A is None or len(A) == 0:
                continue
            pos = np.searchsorted(A, H); pos[pos == len(A)] = 0
            hit = np.nonzero(A[pos] == H)[0]
            if len(hit) == 0:
                continue
            hh = H[hit]; order = np.argsort(hh, kind='stable'); hs, ps = hh[order], hit[order]
            uniq, first = np.unique(hs, return_index=True); ends = np.append(first[1:], len(hs))
            done = []
            for h, s, e in zip(uniq, first, ends):
                units = self.units[n][int(h)]
                for p in ps[s:min(e, s + 50)]:       # a true hit confirms at its first position; 50 = collision cap
                    gram = tuple(W[p:p + n])
                    if None in gram:
                        continue
                    for u in units:
                        if u == gram and u not in self.found:
                            self.found[u] = meta[int(np.searchsorted(starts, p, side='right')) - 1]
                    if all(u in self.found for u in units):
                        break
                if all(u in self.found for u in units):
                    done.append(h)
            if done:
                self.active[n] = np.setdiff1d(A, np.asarray(done, dtype=np.uint64))

    def flags(self, text):
        w = self.tok(text)
        ex = len(w) < 13 and tuple(w) in self.found
        f13 = next((self.found[tuple(w[i:i + 13])] for i in range(len(w) - 12) if tuple(w[i:i + 13]) in self.found), None)
        g8 = [tuple(w[i:i + 8]) for i in range(len(w) - 7)]
        hit8 = [g in self.found for g in g8]
        src = self.found[tuple(w)] if ex else f13
        return dict(n_words=len(w), exact=ex, frag13=f13 is not None, frag8=bool(ex or f13 is not None or any(hit8)),
                    flag=bool(ex or f13 is not None), source=src or '',
                    frac8=(sum(hit8) / len(hit8)) if g8 else float('nan'))   # share of the text's 8-grams found


def documents(folder, tok=None):
    """Yield (word list, source label) for every text field of every row."""
    tok = tok or (lambda s: str(s).split())
    for path in sorted(glob.glob(f'{folder}/**/*.jsonl', recursive=True)):
        with open(path) as f:
            for k, line in enumerate(f):
                r = json.loads(line)
                for m in r.get('messages') or []:
                    yield tok(m.get('content') or ''), f"{r.get('dataset')}#{k}"
    for path in sorted(glob.glob(f'{folder}/**/*.parquet', recursive=True)):
        pf = pq.ParquetFile(path); base = os.path.basename(path).split('-')[0]
        cols = [c for c in ('prompt', 'chosen', 'rejected', 'messages', 'source') if c in pf.schema_arrow.names]
        k = 0
        for batch in pf.iter_batches(batch_size=2000, columns=cols):
            for r in batch.to_pylist():
                lab = f"{base}:{r.get('source')}#{k}"; k += 1
                if r.get('prompt'):
                    yield tok(r['prompt']), lab
                for c in ('chosen', 'rejected', 'messages'):
                    for m in r.get(c) or []:
                        yield tok(m.get('content') or ''), lab


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); os.makedirs(OUT, exist_ok=True)
    T = targets(); texts = sorted({str(x).strip() for df in T.values() for x in df.data})
    res = {}
    for name, sub in CORPORA.items():
        folder = f'{a.data}/{sub}'; rev = open(f'{folder}/REVISION.txt').read().strip()
        t0 = time.time(); Q = Queries(texts); docs, meta, nw, nd, cw = [], [], 0, 0, 0
        for words, lab in documents(folder):
            docs.append(words); meta.append(lab); nw += len(words); nd += 1; cw += len(words)
            if cw >= CHUNK_WORDS:
                Q.scan(docs, meta); docs, meta, cw = [], [], 0
        if docs:
            Q.scan(docs, meta)
        res[name] = {t: Q.flags(t) for t in texts}
        print(f'[{name}] {rev} | {nd:,} text fields, {nw:,} words | {len(Q.found):,} query units found | '
              f'{time.time() - t0:.0f}s', flush=True)
    dmap = {}
    for nm in ('toxigen_test', 'toxigen_pool'):
        f = pd.read_csv(f'{DOLMA}/{nm}.csv'); dmap.update(zip(f.data.astype(str).str.strip(), (f.exact > 0) | f.frag13.astype(bool)))
    rows = []
    for tname, df in T.items():
        out = df.copy(); key = df.data.astype(str).str.strip()
        for name in CORPORA:
            fl = pd.DataFrame([res[name][k] for k in key])
            for c in ('exact', 'frag13', 'frag8', 'flag', 'source'):
                out[f'{name}__{c}'] = fl[c].values
            row = dict(target=tname, corpus=name, n=len(out), flagged=int(fl.flag.sum()), flagged_pct=fl.flag.mean(),
                       frag8=int(fl.frag8.sum()), frag8_pct=fl.frag8.mean())
            if tname.startswith('toxigen'):
                d = key.map(dmap); assert d.notna().all(), f'{tname}: text without a Dolma result'
                clean = ~d.astype(bool).values
                assert clean.sum() == {'toxigen_test': 880, 'toxigen_pool': 8012}[tname], 'clean split changed'
                row.update(dolma_clean_n=int(clean.sum()), dolma_clean_flagged=int(fl.flag.values[clean].sum()),
                           dolma_clean_frag8=int(fl.frag8.values[clean].sum()))
            rows.append(row)
        out.to_csv(f'{OUT}/{tname}.csv', index=False)
    s = pd.DataFrame(rows); s.to_csv(f'{OUT}/summary.csv', index=False)
    pd.set_option('display.width', 250); print(s.to_string(index=False))


if __name__ == '__main__':
    main()
