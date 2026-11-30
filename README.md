# Self-Train, Then Buy

Code, data splits, teacher scores and run outputs for

> **Self-Train, Then Buy: Budgeted Adaptation of Hate-Speech Classifiers under Cross-Dataset Shift**
> Gal Shubeli, Dan Vilenchik, Tal Golan. *Findings of the Association for Computational Linguistics: EACL 2027.*
> arXiv: [2611.37244](https://arxiv.org/abs/2611.37244)

A BERT classifier trained on one hate-speech dataset is adapted to another using an unlabeled target pool, a prompted
LLM teacher, and a budget of up to 2,000 purchased target labels. We compare zero-human-label policies (BERT
self-training, agreement self-training, LLM-to-BERT distillation), label-only adaptation, and a hybrid that first
trains on teacher pseudo-labels and then buys labels. The comparison covers all six transfers among Davidson, HatEval and
HateXplain, three teachers (LLaMA-3-8B-Instruct, OLMo-7B-0724-Instruct, OLMo-1B-0724-Instruct), and a decontaminated
ToxiGen target.

> **Content warning.** The datasets, the two demonstration posts in `src/2_teachers/llama3_label.py`, and the rebuilt
> data files contain offensive and hateful language.

## What is here

```
src/1_data/          corpus download, text rebuild, binarization and splits          (Table 1, App. D)
src/2_teachers/      the ten prompts + demonstrations, LLaMA-3 / OLMo labelling, q(x)  (Sec. 4.2, App. A)
src/3_adaptation/    source BERT, zero-label policies, label-only, hybrid, acquisition (Tables 3-5, S3-S6)
src/4_baselines/     DAPT/TAPT, UDALM, tri-training, pooling, original HatEval test   (Table S2, Sec. 5.2)
src/5_contamination/ Dolma 1.7 and post-training overlap checks                       (App. D)
src/6_analysis/      every reported table and number, recomputed from results/        (all tables)
tables/              the paper's tables: as printed, rendered on GitHub, and regenerated
figures/             Figure 1, drawn by src/6_analysis/figure1_pipeline.py
jobs/                SLURM scripts with the exact arguments of every run
data/textfree/       all inputs the code reads, with post text replaced by corpus references
results/             the run outputs behind every reported number (3 seeds each)
```

`src/README.md` lists every file with what it does and where it appears in the paper.

## 1. The results tables

`tables/README.md` shows every table of the paper; `tables/paper/` has each one exactly as printed (LaTeX), and
`tables/generated/` has the same results recomputed from `results/` when this release was built. To recompute them
yourself (no GPU, no corpora, about a minute):

```bash
pip install numpy==1.24.4 pandas==2.2.2 scikit-learn==1.5.1 scipy==1.14.0 matplotlib==3.9.2   # enough for this section
python src/6_analysis/dataset_table.py        # Table 1 (after section 2, add --corpora data/corpora for the Davidson share in Sec. 4.1)
python src/6_analysis/zero_label_table.py     # Tables 3 and S3, all teachers; teacher errors on confident pool labels (Sec. 5.2)
python src/6_analysis/crossover_table.py      # Table 4, LLaMA-3 (both hybrid first stages)
python src/6_analysis/official_hateval_table.py  # Table 4, original HatEval test rows
python src/6_analysis/acquisition_table.py    # Table 5 (LLaMA-3), Table S1 teacher-entropy row, Table 4 printed gains
python src/6_analysis/appendix_tables.py      # Tables S1 (seed SDs) and S2 (prior-work baselines)
python src/6_analysis/paper_tables.py         # Tables S3-S6 and the OLMo rows of Tables 3-5 -> tables/generated/
python src/6_analysis/results_summary.py      # all teachers, three hybrid rules after distillation -> tables/generated/results_summary.md
python src/6_analysis/selection_audit.py      # Sec. 5.2: purchased labels that replace wrong pseudo-labels
python src/6_analysis/toxigen_numbers.py      # Sec. 5.5, App. D: ToxiGen counts, teacher AUC intervals, hybrid vs label-only
python src/6_analysis/fp32_check.py           # App. A: float32 output-layer check
python src/6_analysis/figure1_pipeline.py     # Figure 1 -> figures/fig1_pipeline.{pdf,png} (requires Arial)
```

These read only `results/` and the label and score columns of `data/textfree/`. Conventions: every cell is a mean over
seeds 42, 43 and 44; the crossover budget B× is the first budget on the 200-label grid whose mean AUC exceeds the
strongest zero-human-label policy; gains printed in the paper are differences of the printed (rounded) values, and the
mean gain is their mean. The LaTeX written by `paper_tables.py` wraps camera-ready cells in `\crupd{}`; define
`\newcommand{\crupd}[1]{#1}` to compile it.

## 2. Rebuild the data (CPU)

The repository ships no third-party post text. To restore it:

```bash
python src/1_data/fetch_corpora.py     # Davidson + HateXplain from GitHub, ToxiGen from the Hugging Face Hub (no login needed)
# HatEval: request SemEval-2019 Task 5 (English) from the organizers and copy
#          hateval2019_en_{train,dev,test}.csv to data/corpora/hateval/
python src/1_data/rebuild_text.py      # data/textfree/ -> data/full/, every text checked by SHA-1
```

The rebuilt files are byte-identical to the files our runs read. See `data/README.md` for every file and column.

Python 3.10 or 3.11 is required: the pinned numpy (1.24.4) and scipy (1.14.0) install only there.
`pip install -r requirements.txt` installs everything, including PyTorch for section 3.

## 3. Re-run the experiments (GPU)

All commands run from the repository root. `jobs/` has the cluster scripts we used, with every argument. They assume
SLURM and an NVIDIA PyTorch 24.09 container, so adapt the scheduler lines to your site.

| Step | Command | Paper |
|---|---|---|
| Source BERT f0 (one per source) | `python src/3_adaptation/train_source_bert.py --dataset davidson` | Sec. 4.2 |
| LLaMA-3 teacher, ten prompts | `python src/2_teachers/llama3_label.py --dataset davidson --ckpt_dir <Meta-Llama-3-8B-Instruct> ...` | Sec. 4.2 |
| OLMo teachers | `jobs/label_olmo7b_instruct.sh`, `jobs/label_olmo1b_instruct.sh` | Sec. 5.4 |
| Raw teacher score q(x) | `python src/2_teachers/build_llama3_scores.py`, `build_olmo_scores.py --tag olmo7bi` | Sec. 3.1 |
| Zero-label policies + hybrid | `LABELER=llama3raw python src/3_adaptation/run_zero_label_and_hybrid.py --pair davidson_to_hateval --seeds 42 43 44 --tau 0.85 --K 6 --b 200 --Kal 10` | Tables 3-5 |
| Same with OLMo | `jobs/run_zero_label_and_hybrid_olmo.sh` (`LABELER=olmo7biraw` / `olmo1biraw`) | Tables S3, S4 |
| Label-only | `jobs/run_label_only.sh`, `jobs/run_label_only_oneshot.sh`, `jobs/run_label_only_committee.sh` | Tables 4, 5 |
| Prior-work baselines | `jobs/run_baseline_*.sh` | Table S2 |
| Original HatEval test set | `jobs/run_official_hateval_zero_label.sh`, `jobs/run_official_hateval_hybrid.sh` | Sec. 5.2 |
| Dolma / post-training overlap | `jobs/run_dolma_overlap.sh`, `python src/5_contamination/posttraining_overlap.py` | App. D |
| ToxiGen target | `python src/3_adaptation/toxigen_adaptation_data.py`, then `jobs/run_toxigen_target.sh` | Tables S5, S6 |

Pseudo-labels use τ = 0.85; hybrid policies buy 200 labels per round up to 2,000; label-only policies buy from 100
labels. BERT is `bert-base-uncased`, 3 epochs, max length 512, batch 64, learning rate 2e-5, class-weighted loss.
Runs are restart-safe: a driver skips finished arms and reuses cached first-stage outputs.

**Models.** We do not ship model weights. The source checkpoints (`models/source_bert/<ds>/<ds>_base_bs64.pth`, about
440 MB each) are rebuilt with `train_source_bert.py`; this reproduces the training recipe, not a bit-identical
checkpoint. Teachers: Meta's original `Meta-Llama-3-8B-Instruct` (run with Meta's `llama3` reference code),
`allenai/OLMo-7B-0724-Instruct-hf` at revision `aba3d33d`, and `hamishivi/OLMo-1B-0724-Instruct-hf` at revision
`152b0d72`. Teacher scores are precomputed in `data/textfree/`, so steps 1 and 2 do not need any LLM.

## How this release was checked

From a fresh clone, in a new Python 3.10 environment with the pinned packages:
- section 1 reruns the analysis scripts; each output is identical to the file in `tables/generated/`, and every value
  printed in the paper's tables (`tables/paper/`, extracted from the arXiv source) is found in those outputs;
- section 2 downloads Davidson, HateXplain and ToxiGen, takes HatEval from the official files, and rebuilds all 89 data
  files byte-identically to the files our runs read;
- with the source checkpoint, the shipped code recomputes the source BERT AUC of Davidson -> HatEval from the rebuilt
  text (0.7038, Table 3), and a short CPU fine-tuning run exercises the training code. Full training runs need a GPU.

## Notes on the data

* **Splits.** Davidson and HateXplain use a seeded 50/30/20 split (seed 42) into source-training, adaptation pool and
  test (`split` = `train`, `val`, `test`). HatEval uses a 2,000 / 5,000 / 2,000 re-split of the official training
  partition that was drawn without a seed; the shipped files fix it exactly.
* **HateXplain row counts.** Table 1 reports 7,334 / 4,399 / 2,934 HateXplain examples. The runs read 7,421 / 4,432
  / 2,984 rows. The loader joins teacher and BERT scores on the text, and 13 texts that occur more than once in
  HateXplain are multiplied by the join (170 extra rows). We kept the files as the runs used them; the effect on the raw
  teacher's test AUC is at most 0.002.
* **Original HatEval test set.** Section 5.2 also scores policies on the official SemEval-2019 test partition (2,747
  texts after removing duplicates and texts that also occur in training). In our files one HatEval text is the string
  `#NAME?`, a spreadsheet artifact of the original preprocessing; it is kept so that the rebuilt files match the runs.
* **ToxiGen.** Label = sum of the two human toxicity ratings > 5.5 (the LM Evaluation Harness rule). Texts found in
  Dolma 1.7 (whole text or any 13-word window) are removed, leaving 8,012 pool and 880 test texts.

## License

The code is released under the MIT License (`LICENSE`). The corpora, and our files derived from them, keep the terms of
the original datasets; see `data/README.md`.

## Citation

```bibtex
@inproceedings{shubeli-etal-2027-self-train,
  title     = {Self-Train, Then Buy: Budgeted Adaptation of Hate-Speech Classifiers under Cross-Dataset Shift},
  author    = {Shubeli, Gal and Vilenchik, Dan and Golan, Tal},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027},
  note      = {arXiv:2611.37244}
}
```
