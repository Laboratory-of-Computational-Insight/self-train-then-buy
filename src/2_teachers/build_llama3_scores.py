#!/usr/bin/env python3
"""
Produce the TRULY-FREE LLaMA-3 signal files ("llama3raw"): the LLaMA probability is the
raw 10-prompt-vote MEAN (no logistic regression, no target-train gold) instead of the
in-domain LR output `prob_log_1`. These plug into the existing `LABELER` env switch in
data_loading.load_and_merge_data with NO code change:

  LABELER=llama3      -> log_2_llama3_<ds>_labeled.csv        (prob_log_1 = in-domain LR  -> NOT free)
  LABELER=llama3raw   -> log_2_llama3raw_<ds>_labeled.csv     (prob_log_1 = raw vote mean -> FREE)

BERT (M0) inputs are untouched. hateval uses the experiment re-split
(hateval_llama3raw_run_run_{train,val,test}.csv); its raw mean is recovered by exact text
match against log_2_llama3_hateval_labeled.csv (verified 100% coverage).

Run from the repo root:  python3 src/2_teachers/build_llama3_scores.py
"""
import os
import numpy as np
import pandas as pd

DATA = "data/full"
VC = [f"prob_Q{i}_1" for i in range(1, 11)]


def raw_mean(df):
    return df[VC].astype(float).clip(1e-6, 1 - 1e-6).mean(axis=1).values


def make_perdataset(ds):
    """davidson / hatexplain / (hateval SemEval file): copy log_2_llama3_<ds> with prob_log_1 := raw mean."""
    src = f"{DATA}/log_2_llama3_{ds}_labeled.csv"
    d = pd.read_csv(src)
    r = raw_mean(d)
    d["prob_log_1"] = r
    d["prob_log_0"] = 1.0 - r
    d["label_log"] = (r >= 0.5).astype(int)
    out = f"{DATA}/log_2_llama3raw_{ds}_labeled.csv"
    d.to_csv(out, index=False)
    from sklearn.metrics import roc_auc_score
    te = d["split"] == "test"
    auc = roc_auc_score(d.loc[te, "label"], d.loc[te, "prob_log_1"])
    print(f"  wrote {out}  (rows={len(d)}, test-AUC raw={auc:.3f})")


def make_hateval_resplit():
    """hateval experiment re-split: replace llama_prob_* with the raw mean, matched by text."""
    votes = pd.read_csv(f"{DATA}/log_2_llama3_hateval_labeled.csv")
    tmap = dict(zip(votes["data"].astype(str), raw_mean(votes)))
    for sp in ["train", "val", "test"]:
        f = f"{DATA}/hateval_llama3_run_run_{sp}.csv"
        d = pd.read_csv(f)
        r = d["data"].astype(str).map(tmap)
        assert r.notna().all(), f"unmatched rows in {sp}: {r.isna().sum()}"
        d["llama_prob_1"] = r.values
        d["llama_prob_0"] = 1.0 - r.values
        d["llama_pred"] = (r.values >= 0.5).astype(int)
        out = f"{DATA}/hateval_llama3raw_run_run_{sp}.csv"
        d.to_csv(out, index=False)
    from sklearn.metrics import roc_auc_score
    te = pd.read_csv(f"{DATA}/hateval_llama3raw_run_run_test.csv")
    print(f"  wrote hateval_llama3raw_run_run_{{train,val,test}}  "
          f"(test rows={len(te)}, test-AUC raw={roc_auc_score(te['label'], te['llama_prob_1']):.3f})")


if __name__ == "__main__":
    assert os.path.isdir(DATA), f"run from repo root; missing {DATA}"
    print("Building TRULY-FREE llama3raw files (raw 10-vote mean):")
    for ds in ["davidson", "hatexplain"]:
        make_perdataset(ds)
    make_perdataset("hateval")   # SemEval-split file, for completeness / non-resplit use
    make_hateval_resplit()       # the experiment re-split actually used for hateval-as-target
    print("Done.")
