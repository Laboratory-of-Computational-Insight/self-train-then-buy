# Results

Raw run outputs, one JSON per transfer and seed (`<source>_to_<target>_s<seed>.json`, seeds 42, 43, 44). The scripts in
`src/6_analysis/` turn them into the paper's tables.

| Directory | Written by | Paper |
|---|---|---|
| `zero_label_and_hybrid/llama3raw/` | `src/3_adaptation/run_zero_label_and_hybrid.py` (LLaMA-3 teacher) | Tables 3, 4, 5 |
| `zero_label_and_hybrid/olmo7biraw/`, `olmo1biraw/` | same driver, OLMo teachers | Tables 5, S3, S4 |
| `toxigen/<teacher>/`, `toxigen/labelonly/` | same drivers with the ToxiGen target | Tables S5, S6 |
| `label_only/round_by_round/` | `src/3_adaptation/run_label_only.py` | Tables 4, 5 |
| `label_only/oneshot/` | `src/3_adaptation/run_label_only_oneshot.py` (random, teacher entropy) | Table 5 |
| `label_only/committee/` | `run_label_only.py` with the JSD committee rule | Table 5 |
| `baselines/{dapt_tapt,udalm,tri_training,multi_source_pooling}/` | `src/4_baselines/` | Table S2 |
| `official_hateval/{zero_label,hybrid}/` | `src/4_baselines/official_hateval_*.py` | Sec. 5.2 |
| `selection_audit/llama3raw/` | hybrid runs that log which purchased labels replace wrong pseudo-labels | Sec. 5.2 |
| `flat/full_{pure_st,hybrid}.csv` | every round and budget of the LLaMA-3 runs, one row each | Table S1 |

In each `zero_label_and_hybrid` file, `pure_st.<arm>.traj` holds the zero-label policies round by round
(`bert_conf` = BERT self-training, `jsd_agree` = agreement self-training, `llama_conf` = LLM distillation) and
`hybrid.<first stage>__<rule>.phase2` holds the hybrid budget curve (`n_gold`, `auc`, `minrec`).

`flat/` is the file used for the paper. Re-running `src/6_analysis/flatten_results.py` adds 180 rows for the
teacher-entropy hybrid arm, which was run after the file was made; the other 1,800 rows are identical and Tables S1
and S2 do not change.

Text-bearing outputs of the contamination checks are under `data/textfree/contamination/`, since their rebuilt
versions contain post text. Some JSON files keep internal run names in their metadata (for example a `mode` field);
these are labels only.
