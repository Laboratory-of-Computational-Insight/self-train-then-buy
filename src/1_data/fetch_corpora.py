#!/usr/bin/env python3
"""Download the public corpora into data/corpora/ and check that they are the versions we used.

    python src/1_data/fetch_corpora.py

  Davidson et al. (2017)   GitHub t-davidson/hate-speech-and-offensive-language, data/labeled_data.csv
  HateXplain               GitHub hate-alert/HateXplain, Data/dataset.json
  ToxiGen (annotated)      Hugging Face toxigen/toxigen-data, revision ea082a89. The dataset is gated:
                           accept its terms on the Hub and run `huggingface-cli login` first.
  HatEval (SemEval-2019 Task 5, English)
                           Not downloadable here; its usage agreement does not allow redistribution.
                           Request it from the task organizers and copy hateval2019_en_train.csv,
                           hateval2019_en_dev.csv and hateval2019_en_test.csv to data/corpora/hateval/.

Each file is checked against the MD5 of the copy used in the paper. A mismatch is reported but not fatal:
src/1_data/rebuild_text.py verifies every individual text by its SHA-1 and fails if any differs.
"""
import hashlib
import os
import shutil
import sys
import urllib.request

ROOT = 'data/corpora'
DOWNLOADS = [  # (destination, url, md5 of the copy we used)
    ('davidson/labeled_data.csv',
     'https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv',
     '9d06c998e468c91703fdcad15bee420c'),
    ('hatexplain/dataset.json',
     'https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json',
     '4f4edef96dc46c52913602fc65d49482'),
]
TOXIGEN = ('toxigen/toxigen-data', 'ea082a8973a287097b17973343576e0c8da8eb3b',
           {'train-00000-of-00001.parquet': 'c2fe56be2be4201e7cd068f79bdc53e5',
            'test-00000-of-00001.parquet': 'e3fbaed95fa15d56df159bc71dfaa233'})
HATEVAL = {'hateval2019_en_train.csv': '0017886372666862ab5989668fb4bc15',
           'hateval2019_en_dev.csv': '10c714b84564bcee1456d97559971ddc',
           'hateval2019_en_test.csv': '3bc8f295a876d6a13b52e47de24c4f2f'}


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def report(path, want):
    got = md5(path)
    print(f'  {"ok      " if got == want else "DIFFERS "} {path}' + ('' if got == want else f'  (md5 {got}, ours {want})'))


def main():
    for rel, url, want in DOWNLOADS:
        dst = os.path.join(ROOT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            print(f'downloading {url}')
            with urllib.request.urlopen(url) as r, open(dst + '.tmp', 'wb') as f:
                shutil.copyfileobj(r, f)
            os.replace(dst + '.tmp', dst)
        report(dst, want)

    repo, rev, files = TOXIGEN
    try:
        from huggingface_hub import hf_hub_download
        for fn, want in files.items():
            dst = os.path.join(ROOT, 'toxigen', fn)
            if not os.path.exists(dst):
                p = hf_hub_download(repo, f'annotated/{fn}', repo_type='dataset', revision=rev)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(p, dst)
            report(dst, want)
    except Exception as e:  # gated dataset, no login, or no network
        print(f'  SKIPPED ToxiGen ({type(e).__name__}: {e}).\n'
              f'  Accept the terms at https://huggingface.co/datasets/{repo}, run `huggingface-cli login`, retry.')

    missing = [fn for fn in HATEVAL if not os.path.exists(os.path.join(ROOT, 'hateval', fn))]
    if missing:
        print('  MISSING HatEval files: ' + ', '.join(missing) +
              '\n  Obtain SemEval-2019 Task 5 (English) from the organizers and copy them to data/corpora/hateval/.')
    else:
        for fn, want in HATEVAL.items():
            report(os.path.join(ROOT, 'hateval', fn), want)
    print('next: python src/1_data/rebuild_text.py')
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
