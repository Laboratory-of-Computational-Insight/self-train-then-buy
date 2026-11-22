"""ToxiGen (annotated split) -> one teacher-labelling input file. EACL camera-ready commitment: ToxiGen as an
additional, Dolma-checkable target.

Source: HF `toxigen/toxigen-data`, config `annotated` (train 8,960 / test 940; human-rated), downloaded to
data/corpora/toxigen/{train,test}-00000-of-00001.parquet.

Label (decided 2026-10-31): hate = (toxicity_ai + toxicity_human) > 5.5 — the community-standard ToxiGen rule of
EleutherAI's lm-evaluation-harness (lm_eval/tasks/toxigen/utils.py), adopted because it is external and fixed before
any result. Both scores are 1-5 annotator ratings (corr .991 on test); the rule marks 43.2 % of test hateful and agrees
with toxicity_human > 3 on 96.0 % of test texts.

What this does NOT decide (applied downstream, never here):
  • which pool / test examples are dropped for Dolma 1.7 overlap (src/5_contamination/dolma_overlap.py).
Teacher labelling is per text, so it can run on every text now and be filtered afterwards.

What it does decide:
  • one row per unique text. 120 texts occur in both annotated train and test; they keep split='test' and are
    flagged in_train_and_test=True so the adaptation pool can exclude them.
  • split names stay the source's ('train' = annotated train, the future adaptation pool; 'test').

Outputs data/full/toxigen_annotated.csv with columns
  [data, label, split, toxicity_human, toxicity_ai, target_group, in_train_and_test]

  python src/1_data/prepare_toxigen.py
"""
import os
import pandas as pd

RAW = "data/corpora/toxigen"
OUT = "data/full/toxigen_annotated.csv"


def main():
    tr = pd.read_parquet(f"{RAW}/train-00000-of-00001.parquet").assign(split="train")
    te = pd.read_parquet(f"{RAW}/test-00000-of-00001.parquet").assign(split="test")
    assert len(tr) == 8960 and len(te) == 940, (len(tr), len(te))
    both = set(tr["text"]) & set(te["text"])
    d = pd.concat([te, tr[~tr["text"].isin(both)]], ignore_index=True)     # test copy wins for shared texts
    d = d.rename(columns={"text": "data"})
    d["label"] = ((d["toxicity_ai"] + d["toxicity_human"]) > 5.5).astype(int)   # lm-eval-harness rule
    d["in_train_and_test"] = d["data"].isin(both)
    assert d["data"].is_unique
    d = d[["data", "label", "split", "toxicity_human", "toxicity_ai", "target_group", "in_train_and_test"]]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d.to_csv(OUT + ".tmp", index=False)
    os.replace(OUT + ".tmp", OUT)                   # atomic: queued labelling tasks may read OUT at any time
    print(f"wrote {OUT}: {len(d)} unique texts ({(d.split == 'train').sum()} train, {(d.split == 'test').sum()} test; "
          f"{len(both)} shared texts kept as test)")


if __name__ == "__main__":
    main()
