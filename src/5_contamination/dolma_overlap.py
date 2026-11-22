#!/usr/bin/env python3
"""Dolma 1.7 overlap check (EACL camera-ready commitment: ToxiGen + training-data leakage for the OLMo teachers).

OLMo-0724 was trained on Dolma 1.7, which is searchable through the public infini-gram API (index
v4_dolma-v1_7_llama, exact n-gram counts). For each text:
  exact  — count of the full text string in Dolma
  frag13 — True if ANY window of 13 consecutive whitespace words occurs in Dolma (the decontamination rule,
           GPT-3 convention; texts shorter than 13 words fall back to the exact check)
  frag8  — the same with 8-word windows (stricter sensitivity rule; only queried where frag13 is False,
           since a 13-word hit contains 8-word hits)
Flag for exclusion (primary rule): exact > 0 or frag13. Every query is cached (restart-safe, re-runnable).
Rule fixed 2026-10-31 before any result was seen; the earlier search behind the commitment's "31 of 940" was not
available and is redone here.

What a count means. The API tokenizes the query with the Llama-2 tokenizer and counts that token sequence, so a
hit is a real occurrence of the words; a miss can be an occurrence tokenized differently in context (e.g. glued to
the preceding character) or with different whitespace. The flags are therefore a LOWER bound on overlap.

AND / OR (fixed 2 Nov 2026). The API reads ' AND ' and ' OR ' inside a query as boolean operators (documents that
contain both clauses / either clause), not as words of a phrase. A query is detected as parsed that way from the
API's own response (nested token_ids, one list per clause); its exact phrase count is then taken with query_ids =
the clauses' tokens re-joined by the AND / OR tokens. These exact counts are kept in cache_cnf_exact.jsonl and take
precedence over the boolean counts that cache.jsonl recorded for such queries before the fix (kept as a record).
Finished CSVs are re-checked on the rows whose queries contain AND / OR (atomic rewrite; logged).

  python3 src/5_contamination/dolma_overlap.py            # all targets, in priority order
Outputs data/full/contamination/dolma/<name>.csv  (+ cache.jsonl, cache_cnf_exact.jsonl)
"""
import json, os, re, sys, threading, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

API = 'https://api.infini-gram.io/'
INDEX = 'v4_dolma-v1_7_llama'
OUT = 'data/full/contamination/dolma'
CACHE = f'{OUT}/cache.jsonl'
EXACT_CACHE = f'{OUT}/cache_cnf_exact.jsonl'     # exact phrase counts for queries the API would parse as AND / OR
THREADS = 8
MAYBE_CNF = re.compile(r'(^|\s)(AND|OR)(\s|$)')  # superset of what the API parses; the response decides
_lock = threading.Lock()
_cache = {}
_exact = {}
_op_ids = {}


def load_cache():
    for path, store in ((CACHE, _cache), (EXACT_CACHE, _exact)):
        if os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line); store[r['q']] = r['count']
                except Exception:
                    pass


def _post(payload):
    """One API call (retries with backoff on API errors)."""
    body = json.dumps({'index': INDEX, **payload}).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(API, data=body, headers={'Content-Type': 'application/json'})
            r = json.loads(urllib.request.urlopen(req, timeout=60).read())
            if 'error' in r:
                raise RuntimeError(r['error'])
            return r
        except Exception as e:
            time.sleep(min(60, 2 ** attempt))
            err = e
    raise RuntimeError(f'query failed 8 times: {str(payload.get("query", payload))[:60]!r}: {err}')


def _store(path, store, q, c):
    with _lock:
        store[q] = c
        with open(path, 'a') as f:
            f.write(json.dumps({'q': q, 'count': c}) + '\n')
        if store is _cache and len(_cache) % 1000 == 0:      # heartbeat: a silent log means a dead process
            print(f'  {time.strftime("%H:%M:%S")} cache {len(_cache)} queries', flush=True)


def op_id(word):
    """Token id of '▁AND' / '▁OR' from the API's own tokenizer ('AND.' is not an operator query)."""
    if word not in _op_ids:
        r = _post({'query_type': 'count', 'query': f'{word}.'})
        assert r['tokens'][0] == f'▁{word}', r
        _op_ids[word] = r['token_ids'][0]
    return _op_ids[word]


def phrase_ids(nested):
    """Clauses [[disjunct token ids, ...], ...] of an AND / OR parse -> the token ids of the original phrase."""
    ids = []
    for ci, clause in enumerate(nested):
        if ci:
            ids.append(op_id('AND'))
        for di, disj in enumerate(clause):
            if di:
                ids.append(op_id('OR'))
            ids.extend(disj)
    return ids


CNF_FIX = None                                    # set once per process by cnf_self_test()


def cnf_self_test():
    """The AND / OR fix needs the API to (a) return nested token_ids for an AND query and (b) accept query_ids.
    Checked once per process on a fixed phrase; if either fails the fix is switched OFF (old behaviour, loud log)
    so that a changed API can never stop the search itself."""
    global CNF_FIX
    try:
        plain = _post({'query_type': 'count', 'query': 'I LOVE MY COUNTRY'})
        by_ids = _post({'query_type': 'count', 'query_ids': plain['token_ids']})
        both = _post({'query_type': 'count', 'query': 'I LOVE MY COUNTRY AND I LOVE MY'})
        CNF_FIX = (int(by_ids['count']) == int(plain['count']) and isinstance(plain['token_ids'][0], int)
                   and isinstance(both['token_ids'][0], list) and op_id('AND') != op_id('OR'))
    except Exception as e:
        print(f'  AND/OR self-test error: {e}', flush=True); CNF_FIX = False
    print(f'  AND/OR exact-phrase fix: {"ON" if CNF_FIX else "OFF (API check failed; boolean counts as before)"}',
          flush=True)


def count(q):
    """Exact Dolma count of the phrase q (cached)."""
    if q in _exact:
        return _exact[q]
    maybe = bool(MAYBE_CNF.search(q)) and CNF_FIX
    if not maybe and q in _cache:
        return _cache[q]
    r = _post({'query_type': 'count', 'query': q})
    tid = r.get('token_ids')
    if maybe and tid is None:
        raise RuntimeError(f'no token_ids in the response for {q[:60]!r}; cannot tell phrase from AND/OR parse')
    if CNF_FIX and tid and isinstance(tid[0], list):   # parsed as AND / OR: count the phrase by its token ids
        c = int(_post({'query_type': 'count', 'query_ids': phrase_ids(tid)})['count'])
        _store(EXACT_CACHE, _exact, q, c)
    elif maybe:                                     # contains AND / OR but the API read it as a phrase
        c = int(r['count']); _store(EXACT_CACHE, _exact, q, c)
    else:
        c = int(r['count']); _store(CACHE, _cache, q, c)
    return c


def windows(words, n):
    return [' '.join(words[i:i + n]) for i in range(len(words) - n + 1)]


def check(text):
    full = str(text).strip()
    words = [w for w in full.split(' ') if w]       # split on spaces only: a newline stays inside its token, so a
    ex = count(full)                                # window reproduces the original substring exactly
    res = {'exact': ex, 'frag13': ex > 0, 'hit13': full if ex > 0 else '', 'frag8': ex > 0, 'n_words': len(words)}
    if ex == 0:
        for w in windows(words, 13):
            if count(w) > 0:
                res.update(frag13=True, frag8=True, hit13=w); break
    if not res['frag8']:
        for w in windows(words, 8):
            if count(w) > 0:
                res['frag8'] = True; break
    return res


def touches_cnf(text):
    full = str(text).strip(); words = [w for w in full.split(' ') if w]
    return any(MAYBE_CNF.search(q) for q in [full] + windows(words, 13) + windows(words, 8))


def recheck(name, path):
    """Re-count, as exact phrases, the rows of a finished CSV whose queries contain AND / OR."""
    out = pd.read_csv(path, keep_default_na=False, na_values=[])
    rows = [i for i, t in enumerate(out['data']) if touches_cnf(t)]
    if not rows:
        return
    cols = ['exact', 'frag13', 'hit13', 'frag8', 'n_words']
    changed = flag_changed = 0
    for i in rows:
        res = check(out.at[i, 'data'])
        old = {c: out.at[i, c] for c in cols}
        if any(str(res[c]) != str(old[c]) for c in cols):
            changed += 1
            for c in cols:
                out.at[i, c] = res[c]
            new_flag = (res['exact'] > 0) or res['frag13']
            flag_changed += int(new_flag != (str(out.at[i, 'flag']) == 'True'))
            out.at[i, 'flag'] = new_flag
    if changed:
        tmp = path + '.tmp'
        out.to_csv(tmp, index=False); os.replace(tmp, path)
    print(f'[{name}] AND/OR re-check: {len(rows)} rows re-counted as exact phrases, {changed} changed, '
          f'{flag_changed} primary flags changed; flagged now {int((out.flag.astype(str) == "True").sum())}', flush=True)


def run(name, df):
    path = f'{OUT}/{name}.csv'
    if os.path.exists(path):
        print(f'[{name}] done already ({path})', flush=True)
        if not CNF_FIX:
            return
        try:
            recheck(name, path)
        except Exception:                           # never let the re-check block the remaining searches
            print(f'[{name}] AND/OR re-check FAILED (search continues):\n{traceback.format_exc()}', flush=True)
        return
    t0 = time.time(); texts = df['data'].tolist()
    with ThreadPoolExecutor(THREADS) as ex:
        res = list(ex.map(check, texts))
    out = df[['data', 'split']].reset_index(drop=True).join(pd.DataFrame(res))
    out['flag'] = (out['exact'] > 0) | out['frag13']
    out.to_csv(path, index=False)
    print(f'[{name}] n={len(out)}  exact>0: {(out.exact > 0).sum()}  frag13: {out.frag13.sum()}  '
          f'flag (primary): {out.flag.sum()} ({out.flag.mean()*100:.1f}%)  frag8: {out.frag8.sum()}  '
          f'({time.time()-t0:.0f}s, cache {len(_cache)})', flush=True)


def main():
    os.makedirs(OUT, exist_ok=True); load_cache(); cnf_self_test()
    tg = pd.read_csv('data/full/toxigen_annotated.csv')
    targets = [('toxigen_test', tg[tg.split == 'test']), ('toxigen_pool', tg[tg.split == 'train'])]
    for ds in ['davidson', 'hatexplain']:
        d = pd.read_csv(f'data/full/log_2_llama3_{ds}_labeled.csv')
        targets += [(f'{ds}_test', d[d.split == 'test']), (f'{ds}_pool', d[d.split == 'val'])]
    for sp, nm in [('test', 'hateval_test'), ('val', 'hateval_pool')]:
        targets.append((nm, pd.read_csv(f'data/full/hateval_llama3raw_run_run_{sp}.csv').assign(split=sp)))
    order = ['toxigen_test', 'toxigen_pool', 'davidson_test', 'hateval_test', 'hatexplain_test',
             'davidson_pool', 'hateval_pool', 'hatexplain_pool']
    tmap = dict(targets)
    names = [n for n in order if n in tmap] if len(sys.argv) == 1 else sys.argv[1:]
    for n in names:
        run(n, tmap[n])


if __name__ == '__main__':
    main()
