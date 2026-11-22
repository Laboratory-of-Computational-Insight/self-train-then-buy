#!/usr/bin/env python3
"""Restore the post text into the shipped text-free data files.

The repository ships no third-party post text. In every file under data/textfree/, each text column
`<col>` is replaced by two columns:

    <col>__ref    where the text comes from: 'davidson:<row id>', 'hatexplain:<post_id>',
                  'hateval:<partition>:<id>' or 'toxigen:<split>:<row>' (optionally '|strip')
    <col>__sha1   first 16 hex digits of the SHA-1 of the exact text, used to verify the rebuild

A column that holds a fragment of the row's text (the Dolma overlap files keep the matching 13-word window
in `hit13`) is shipped as `<col>__span`: 'start:end' are character offsets into the restored `data` text,
'w<start>:<end>' a window over its whitespace-separated words joined by single spaces.
One HatEval row's text in our files is the spreadsheet error string '#NAME?' (an artifact of the original
preprocessing, kept so that the rebuilt files are exactly what the runs read); it ships as 'literal:#NAME?'.

This script reads the original corpora from data/corpora/ (see fetch_corpora.py), puts every text back
in its original position, checks every SHA-1, and writes the result to data/full/ under the same
relative path. All other cells are copied as strings, so a rebuilt file is byte-identical to the
file our experiments read. Non-CSV files are copied unchanged.

    python src/1_data/rebuild_text.py                  # data/textfree -> data/full
    python src/1_data/rebuild_text.py --check-only     # verify every reference, write nothing
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

csv.field_size_limit(sys.maxsize)

CORPORA = 'data/corpora'
SRC, DST = 'data/textfree', 'data/full'
REF, SHA, SPAN = '__ref', '__sha1', '__span'
LITERALS = {'#NAME?'}          # non-corpus strings that occur in place of a text in our files


def sha16(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# corpus readers: (ref without transform) -> exact text as our preprocessing produced it
# ---------------------------------------------------------------------------------------------
def read_davidson(root):
    import pandas as pd
    d = pd.read_csv(f'{root}/davidson/labeled_data.csv')
    return {f'davidson:{i}': str(t) for i, t in zip(d['Unnamed: 0'], d['tweet'])}


def read_hatexplain(root):
    j = json.load(open(f'{root}/hatexplain/dataset.json'))
    return {f'hatexplain:{pid}': ' '.join(v['post_tokens']) for pid, v in j.items()}


def read_hateval(root):
    import pandas as pd
    out = {}
    for part in ('train', 'dev', 'test'):
        p = f'{root}/hateval/hateval2019_en_{part}.csv'
        if os.path.exists(p):
            d = pd.read_csv(p)
            out.update({f'hateval:{part}:{i}': str(t) for i, t in zip(d['id'], d['text'])})
    return out


def read_toxigen(root):
    import pandas as pd
    out = {}
    for split in ('train', 'test'):
        p = f'{root}/toxigen/{split}-00000-of-00001.parquet'
        if os.path.exists(p):
            d = pd.read_parquet(p)
            out.update({f'toxigen:{split}:{i}': str(t) for i, t in enumerate(d['text'])})
    return out


READERS = {'davidson': read_davidson, 'hatexplain': read_hatexplain,
           'hateval': read_hateval, 'toxigen': read_toxigen}
TRANSFORMS = {'': lambda s: s, 'strip': lambda s: s.strip()}


def load_corpora(root=CORPORA, needed=None):
    texts = {}
    for name, reader in READERS.items():
        if needed is not None and name not in needed:
            continue
        try:
            texts.update(reader(root))
        except FileNotFoundError as e:
            sys.exit(f'missing corpus file for {name}: {e.filename}\n'
                     f'run `python src/1_data/fetch_corpora.py` first (HatEval must be added by hand).')
    return texts


def resolve(ref, texts):
    if ref.startswith('literal:'):
        return ref[len('literal:'):]
    base, _, fn = ref.partition('|')
    return TRANSFORMS[fn](texts[base])


# ---------------------------------------------------------------------------------------------
def rebuild_csv(src, dst, texts, write=True):
    with open(src, newline='', encoding='utf-8') as f:
        first = f.readline()
        f.seek(0)
        rows = list(csv.reader(f))
    eol = '\r\n' if first.endswith('\r\n') else '\n'     # keep each file's own line terminator
    header = rows[0]
    text_cols = [c[:-len(REF)] for c in header if c.endswith(REF)]
    if not text_cols:
        if write:
            shutil.copyfile(src, dst)
        return 0
    for c in text_cols:
        assert header.index(c + SHA) == header.index(c + REF) + 1, f'{src}: malformed columns for {c}'
    out_header, plan = [], []
    for i, c in enumerate(header):
        if c.endswith(REF):
            out_header.append(c[:-len(REF)]); plan.append(('text', i))
        elif c.endswith(SHA) and c[:-len(SHA)] in text_cols:
            continue
        elif c.endswith(SPAN):
            out_header.append(c[:-len(SPAN)]); plan.append(('span', i))
        else:
            out_header.append(c); plan.append(('copy', i))
    first_text = next(i for kind, i in plan if kind == 'text')
    out, bad = [out_header], 0
    for r in rows[1:]:
        new, restored = [], {}
        for kind, i in plan:
            if kind == 'copy':
                new.append(r[i]); continue
            if kind == 'span':
                if r[i] == '':
                    new.append('')
                else:
                    span, base = r[i], restored[first_text]
                    if span.startswith('w'):        # window over whitespace-normalised words
                        a_, b_ = map(int, span[1:].split(':'))
                        new.append(' '.join(base.split()[a_:b_]))
                    else:
                        a_, b_ = map(int, span.split(':'))
                        new.append(base[a_:b_])
                continue
            ref, h = r[i], r[i + 1]
            if ref == '':                       # empty cell in the original file
                restored[i] = ''
                new.append(''); continue
            t = resolve(ref, texts)
            if sha16(t) != h:
                bad += 1
            restored[i] = t
            new.append(t)
        out.append(new)
    if bad:
        sys.exit(f'{src}: {bad} texts do not match their SHA-1 -- your corpus copy differs from ours')
    if write:
        with open(dst, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f, lineterminator=eol).writerows(out)
    return len(rows) - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--corpora', default=CORPORA)
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--dst', default=DST)
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    texts = load_corpora(a.corpora)
    n_files = n_rows = 0
    for dp, _, fns in os.walk(a.src):
        for fn in sorted(fns):
            src = os.path.join(dp, fn)
            dst = os.path.join(a.dst, os.path.relpath(src, a.src))
            if not a.check_only:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
            if fn.endswith('.csv'):
                n_rows += rebuild_csv(src, dst, texts, write=not a.check_only)
            elif not a.check_only:
                shutil.copyfile(src, dst)
            n_files += 1
    print(f'{"checked" if a.check_only else "rebuilt"} {n_files} files ({n_rows:,} rows) '
          f'{"" if a.check_only else "-> " + a.dst}; every text matched its SHA-1')


if __name__ == '__main__':
    main()
