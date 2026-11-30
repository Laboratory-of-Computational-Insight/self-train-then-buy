# Data

```
data/textfree/   shipped: every file the code reads, with post text replaced by a corpus reference
data/corpora/    not shipped: the original corpora (src/1_data/fetch_corpora.py; HatEval by hand)
data/full/       not shipped: data/textfree/ with the text restored (src/1_data/rebuild_text.py)
```

Training and labelling code reads `data/full/`; the analysis scripts read `data/textfree/` directly, because they use
only labels and scores.

## Text-free format

In every CSV, a text column `data` (or `text`) is replaced by two columns:

| Column | Meaning |
|---|---|
| `data__ref` | `davidson:<row id>`, `hatexplain:<post_id>`, `hateval:<partition>:<id>` or `toxigen:<split>:<row>`; a `\|strip` suffix means leading and trailing whitespace was removed; `literal:#NAME?` is a spreadsheet artifact kept as is |
| `data__sha1` | first 16 hex digits of the SHA-1 of the exact UTF-8 text, checked by the rebuild |

The Dolma overlap files keep the matching 13-word window of each text in `hit13`; it ships as `hit13__span` (`start:end`
character offsets into the text, or `w<start>:<end>` word offsets after whitespace normalization).

Row ids: Davidson = the unnamed first column of `labeled_data.csv`; HateXplain = `post_id` in `dataset.json` (text =
`post_tokens` joined by spaces); HatEval = `id` of `hateval2019_en_<partition>.csv`; ToxiGen = row number in the
`annotated` parquet file of the given split.

## Files

`<teacher>` is one of `llama3raw`, `olmo7biraw`, `olmo1biraw` (the teachers in the paper), or a helper tag below.
`split` is `train` (source training split), `val` (adaptation pool, unlabeled during adaptation) or `test`.

| File | Contents |
|---|---|
| `<ds>_labeled_bert.csv` | the source BERT's probabilities (`probability_class_1`) on every example of `<ds>` |
| `log_2_<teacher>_<ds>_labeled.csv` | gold `label`, `split`, the ten per-prompt teacher probabilities `prob_Q1_1` ... `prob_Q10_1`, and `prob_log_1` |
| `hateval_<teacher>_run_run_{train,val,test}.csv` | the HatEval 2,000 / 5,000 / 2,000 re-split with BERT (`bert_prob_1`) and teacher (`llama_prob_1`) scores |
| `hateval_100625_run_run_*.csv` | the same HatEval re-split with the earlier LLaMA labelling run (the loader's default when `LABELER` is unset) |
| `<teacher>_pool_tau85.json`, `<teacher>_toxigen_pool_tau85.json` | number of pool examples with teacher confidence ≥ 0.85 (run gate) |
| `toxigen_annotated.csv` | the 9,780 unique annotated ToxiGen texts with the binary label, both toxicity ratings and `in_train_and_test` |
| `toxigen_clean_split.csv` | all 9,780 ToxiGen texts with their pool (`val`, 8,840) or test (940) assignment and the Dolma `flagged` mark; unflagged = the 8,012 pool and 880 test texts used |
| `toxigen_votes/toxigen_{llama3,olmo7bi,olmo1bi}.csv` | per-prompt teacher probabilities on ToxiGen |
| `signals/` | full-HatEval teacher files (all official partitions), used for the original-test evaluation and the baselines |
| `contamination/dolma/` | per-text Dolma 1.7 overlap (`exact`, `frag13`, `frag8`, `flag`) and the flagged-versus-clean summaries |
| `contamination/posttraining/` | per-text overlap with Tulu 2 SFT and both UltraFeedback sets, plus the robustness variant |

`prob_log_1` is the teacher score used by the code. In `*raw` files it is the raw teacher score q(x), the mean of the
ten prompt probabilities, which uses no target labels. In the helper tags `llama3`, `olmo7bi`, `olmo1bi` it is a
logistic-regression combination of the ten prompts fitted on target labels; these files are inputs to
`build_*_scores.py` and are not used as a teacher in the paper. `log_2_llama_<ds>_labeled.csv` holds an earlier
LLaMA labelling run and serves only as the text, label and split source for the LLaMA-3 labelling script.

## Corpora and terms

| Corpus | Source | Terms |
|---|---|---|
| Davidson et al. (2017) | github.com/t-davidson/hate-speech-and-offensive-language | see that repository |
| HateXplain (Mathew et al., 2021) | github.com/hate-alert/HateXplain | see that repository |
| HatEval (Basile et al., 2019) | SemEval-2019 Task 5 organizers | usage agreement; text not redistributable |
| ToxiGen (Hartvigsen et al., 2022) | huggingface.co/datasets/toxigen/toxigen-data (`annotated`, revision ea082a89) | public on the Hub; see the dataset card for its terms |

The labels, scores and split assignments in `data/textfree/` are derived from these corpora and are shared for
research reproducibility under the same terms.
