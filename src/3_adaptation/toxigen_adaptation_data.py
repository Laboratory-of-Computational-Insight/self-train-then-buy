#!/usr/bin/env python3
"""Build the ToxiGen target files for the adaptation runs (EACL commitment 13), Dolma-clean split.

ToxiGen = the 9,780 human-annotated texts (data/full/toxigen_annotated.csv; label = lm-eval rule,
toxicity_ai + toxicity_human > 5.5). Texts flagged by the Dolma 1.7 primary rule (exact match or any 13-word window;
src/5_contamination/dolma_overlap.py -> data/full/contamination/dolma/toxigen_{test,pool}.csv) are EXCLUDED:
  pool  (split 'val')  = annotated train split minus flagged  -> 8,012 texts (unlabelled during adaptation)
  test  (split 'test') = annotated test split minus flagged   ->   880 texts (evaluation only)
No pool text equals a test text (checked 2026-11-02).

Outputs (the existing LABELER switch in paper_src/3_adaptation/data_loading.py picks them up, no code change):
  data/full/log_2_<tag>raw_toxigen_labeled.csv   prob_log_1 = raw mean of the teacher's ten prompt votes
  data/full/toxigen_labeled_bert.csv             PLACEHOLDER bert_prob = 0.5: the loader requires the columns, but
                                                        the adaptation arms recompute BERT probabilities from the source
                                                        model; only the unused DAS column reads them.
  data/full/<tag>raw_toxigen_pool_tau85.json     number of pool texts with teacher confidence >= .85 (run gate)
  data/full/toxigen_clean_split.csv              the split itself (text, label, split, flagged) for the record
Writes are atomic (tmp + rename), so concurrent array tasks can all call this safely; teachers whose labels do not exist
yet are skipped with a message.

  python3 src/3_adaptation/toxigen_adaptation_data.py            # all teachers available
"""
import json, os, sys
import numpy as np, pandas as pd

D = 'data/full'
DOLMA = 'data/full/contamination/dolma'
TEACHERS = {'llama3raw': 'data/full/toxigen_votes/toxigen_llama3.csv',      # the paper's LLaMA-3 votes (as stored)
            'olmo7biraw': 'data/full/toxigen_votes/toxigen_olmo7bi.csv',     # OLMo-7B-0724-Instruct
            'olmo1biraw': 'data/full/toxigen_votes/toxigen_olmo1bi.csv'}     # OLMo-1B-0724-Instruct (hamishivi)
Q = [f'prob_Q{i}_1' for i in range(1, 11)]


def atomic_csv(df, path):
    tmp = f'{path}.tmp{os.getpid()}'
    df.to_csv(tmp, index=False); os.replace(tmp, path)


def clean_split():
    t = pd.read_csv(f'{D}/toxigen_annotated.csv')
    flagged = np.zeros(len(t), dtype=bool)
    for name, sp in [('toxigen_test', 'test'), ('toxigen_pool', 'train')]:
        f = pd.read_csv(f'{DOLMA}/{name}.csv'); idx = np.where(t.split.values == sp)[0]
        assert len(f) == len(idx) and (f.data.astype(str).values == t.data.astype(str).values[idx]).all(), name
        flagged[idx] = ((f.exact > 0) | f.frag13.astype(bool)).values
    t['flagged'] = flagged
    t['split'] = t.split.map({'train': 'val', 'test': 'test'})            # pipeline: 'val' = adaptation pool
    keep = ~t.flagged
    assert (keep & (t.split == 'val')).sum() == 8012 and (keep & (t.split == 'test')).sum() == 880, 'clean split changed'
    return t, keep


def main():
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    t, keep = clean_split()
    atomic_csv(t[['data', 'label', 'split', 'flagged']], f'{D}/toxigen_clean_split.csv')
    c = t[keep].reset_index(drop=True)
    bert = c[['data']].drop_duplicates('data').assign(probability_class_0=0.5, probability_class_1=0.5, predicted_label=0)
    atomic_csv(bert, f'{D}/toxigen_labeled_bert.csv')
    for tag, path in TEACHERS.items():
        if not os.path.exists(path):
            print(f'[toxigen] {tag}: labels not there yet ({path}), skipped'); continue
        r = pd.read_csv(path)
        assert len(r) == len(t) and (r.data.astype(str).values == t.data.astype(str).values).all(), f'{tag} rows misaligned'
        q = r[Q].mean(axis=1).values[keep.values]
        out = c[['data', 'label', 'split']].assign(prob_log_0=1 - q, prob_log_1=q, label_log=(q >= 0.5).astype(int))
        atomic_csv(out, f'{D}/log_2_{tag}_toxigen_labeled.csv')
        pool = out.split == 'val'; n85 = int((np.maximum(q, 1 - q)[pool.values] >= 0.85).sum())
        tmp = f'{D}/{tag}_toxigen_pool_tau85.json.tmp{os.getpid()}'
        json.dump({'toxigen': n85, 'pool': int(pool.sum())}, open(tmp, 'w')); os.replace(tmp, f'{D}/{tag}_toxigen_pool_tau85.json')
        from sklearn.metrics import roc_auc_score
        te = (out.split == 'test').values
        print(f'[toxigen] {tag}: pool {int(pool.sum())}, test {int(te.sum())}, raw teacher test AUC '
              f'{roc_auc_score(out.label[te], q[te]):.3f}, pool >= .85: {n85} ({n85 / pool.sum():.0%})')


if __name__ == '__main__':
    main()
