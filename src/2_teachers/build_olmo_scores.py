#!/usr/bin/env python3
"""Build the genuinely-free OLMo signals ("olmo1braw", "olmo7braw"): the LLM probability is the raw 10-prompt-vote
MEAN (no logistic regression, no target-train gold) — the OLMo twin of make_gemmaraw_free_data.py.

Input:  labeling/olmo_relabel/<ds>_<tag>.csv   (from src/2_teachers/olmo_label.py; rows = log_2_llama3_<ds>_labeled.csv)
Output: data/full/log_2_<tag>_<ds>_labeled.csv             (the 10 votes, like log_2_gemma_*)
        data/full/log_2_<tag>raw_<ds>_labeled.csv          (prob_log_1 := raw vote mean)
        data/full/hateval_<tag>raw_run_run_{train,val,test}.csv  (the experiment re-split, matched by text)
Plugs into the existing LABELER switch with NO code change:  LABELER=<tag>raw

Run from the repo root:  python3 src/2_teachers/build_olmo_scores.py --tag olmo1b
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = "data/full"
VC = [f"prob_Q{i}_1" for i in range(1, 11)]


def raw_mean(df):
    return df[VC].astype(float).clip(1e-6, 1 - 1e-6).mean(axis=1).values


def make_perdataset(tag, ds, in_dir="labeling/olmo_relabel"):
    d = pd.read_csv(f"{in_dir}/{ds}_{tag}.csv")
    ref = pd.read_csv(f"{DATA}/log_2_llama3_{ds}_labeled.csv")
    assert (d["data"].astype(str).values == ref["data"].astype(str).values).all(), \
        f"{ds}: rows differ from log_2_llama3_{ds}_labeled.csv (run the full relabel, not a pilot)"
    assert d[VC].notna().all().all(), f"{ds}: missing votes"
    d[["data", "label", "split"] + VC].to_csv(f"{DATA}/log_2_{tag}_{ds}_labeled.csv", index=False)
    r = raw_mean(d)
    v = d[["data", "label", "split"] + VC].copy()
    v["prob_log_1"] = r
    v["prob_log_0"] = 1.0 - r
    v["label_log"] = (r >= 0.5).astype(int)
    out = f"{DATA}/log_2_{tag}raw_{ds}_labeled.csv"
    v.to_csv(out, index=False)
    te = v["split"] == "test"
    mass = d[[c for c in d.columns if c.startswith("mass01_")]].values.mean() if "mass01_Q1" in d else float("nan")
    print(f"  wrote {out}  (rows={len(v)}, test-AUC raw={roc_auc_score(v.loc[te,'label'], v.loc[te,'prob_log_1']):.3f}, "
          f"mean mass on 0/1={mass:.3f})")


def make_hateval_resplit(tag):
    votes = pd.read_csv(f"{DATA}/log_2_{tag}_hateval_labeled.csv")
    tmap = dict(zip(votes["data"].astype(str), raw_mean(votes)))
    for sp in ["train", "val", "test"]:
        base = pd.read_csv(f"{DATA}/hateval_llama3raw_run_run_{sp}.csv")   # re-split rows + unchanged BERT cols
        r = base["data"].astype(str).map(tmap)
        assert r.notna().all(), f"hateval {sp}: {int(r.isna().sum())} re-split rows have no {tag} vote"
        base["llama_prob_1"] = r.values
        base["llama_prob_0"] = 1.0 - r.values
        base["llama_pred"] = (r.values >= 0.5).astype(int)
        base.to_csv(f"{DATA}/hateval_{tag}raw_run_run_{sp}.csv", index=False)
    te = pd.read_csv(f"{DATA}/hateval_{tag}raw_run_run_test.csv")
    print(f"  wrote hateval_{tag}raw_run_run_{{train,val,test}}  "
          f"(test-AUC raw={roc_auc_score(te['label'], te['llama_prob_1']):.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # olmo7bi / olmo1bi = OLMo-7B- / OLMo-1B-0724-Instruct (chat template); base models: *_qa = plain few-shot, *_tr = chat-style transcript
    ap.add_argument("--tag", required=True, choices=["olmo1b_qa", "olmo1b_tr", "olmo7b_qa", "olmo7b_tr", "olmo7bi", "olmo1bi", "gemma2fixed"])
    ap.add_argument("--in-dir", default="labeling/olmo_relabel",
                    help="folder with <ds>_<tag>.csv votes (gemma2fixed: labeling/gemma_relabel_fixed)")
    a = ap.parse_args()
    assert os.path.isdir(DATA), f"run from repo root; missing {DATA}"
    print(f"Building TRULY-FREE {a.tag}raw files (raw 10-vote mean of {a.tag}):")
    for ds in ["davidson", "hatexplain", "hateval"]:
        make_perdataset(a.tag, ds, a.in_dir)
    make_hateval_resplit(a.tag)    # the experiment re-split actually used for hateval-as-target
    # adaptation-pool examples passing the tau=.85 confidence filter, per target: the gate that
    # jobs/run_zero_label_and_hybrid_olmo.sh reads (a target with < 10 has no pseudo-labels to train on)
    import json
    conf = lambda q: np.maximum(q, 1 - q)
    counts = {ds: int((conf(pd.read_csv(f"{DATA}/log_2_{a.tag}raw_{ds}_labeled.csv").query("split == 'val'")["prob_log_1"]) >= .85).sum())
              for ds in ["davidson", "hatexplain"]}
    counts["hateval"] = int((conf(pd.read_csv(f"{DATA}/hateval_{a.tag}raw_run_run_val.csv")["llama_prob_1"]) >= .85).sum())
    json.dump(counts, open(f"{DATA}/{a.tag}raw_pool_tau85.json", "w"))
    print(f"  pool examples passing tau=.85: {counts}")
    print("Done.")
