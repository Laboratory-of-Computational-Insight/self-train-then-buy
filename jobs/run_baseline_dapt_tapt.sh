#!/bin/bash
# ============================================================================
# DAPT / TAPT BASELINE  —  the missing standard domain-adaptation baseline
#
# Dan asked for a state-of-the-art NLP domain-adaptation technique, not necessarily
# hate-speech-specific, that we can actually run as a baseline here.
#
# CHOSEN METHOD: continued masked-LM pretraining on the unlabeled target pool, then
# supervised fine-tuning on the labeled source split (Gururangan et al. 2020, ACL,
# "Don't Stop Pretraining", ~3k citations — the canonical NLP domain-adaptation family).
# Because our target pool is the task corpus, this is closest to their TAPT variant.
#
# WHY THIS ONE
#   * It is the only DA family shown to WORK on this dataset family: Bose et al. (2021,
#     SocialNLP) found PBLM / PERL / HATN / AAD all UNDERPERFORM no-adaptation transfer,
#     while MLM-on-target was his best method; Bose et al. (2022, Findings ACL) reconfirmed.
#   * Our paper has no continued-pretraining arm, so this is a genuine gap.
#   * The classic self-training baseline is ALREADY in the paper (the `bert_conf` arm is
#     textbook confidence-thresholded pseudo-labelling), as is the no-adaptation baseline
#     (source-only = Antypas et al.'s protocol) and a random-selection control.
#
# CLEAN ABLATION
#   M0   : bert-base -----------------------> train_bert(source)
#   DAPT : bert-base -> MLM(target pool) ---> train_bert(source)
#   Supervised stage identical (same function, same hyperparameters that produced M0).
#
# ZERO TARGET LABELS ANYWHERE, INCLUDING MODEL SELECTION
#   MLM needs no labels, and the MLM-epoch grid {3,10,30} is selected by MLM validation
#   loss on a held-out 10% slice of the pool — an unsupervised criterion. This keeps the
#   baseline comparable to our zero-human-label arms and is stated in the paper.
#
# FAIRNESS: we sweep MLM epochs rather than fixing one, so the baseline is reported at its
# best faith. Under-training a baseline and then beating it is the failure mode we avoid.
#
# SUBMIT:  sbatch jobs/run_baseline_dapt_tapt.sh
# Restart-safe: one JSON per (pair, seed); re-submitting skips completed cells.
# ============================================================================
#SBATCH --job-name=dapt_base
#SBATCH --output=jobs/logs/dapt_%A_%a.out
#SBATCH --error=jobs/logs/dapt_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
LAB="${LAB:-llama3raw}"
SEEDS="${SEEDS:-42 43 44}"
MLM_EPOCHS="${MLM_EPOCHS:-3 10 30}"

PAIRS=(davidson_to_hateval davidson_to_hatexplain hateval_to_davidson \
       hateval_to_hatexplain hatexplain_to_davidson hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}

echo "[$(date)] DAPT/TAPT baseline | LABELER=${LAB} seeds='${SEEDS}' mlm_epochs='${MLM_EPOCHS}'"
echo "[$(date)] task ${SLURM_ARRAY_TASK_ID} -> ${PAIR} on $(hostname)"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export LABELER=${LAB}
  python -u src/4_baselines/dapt_tapt.py \
    --pair ${PAIR} \
    --seeds ${SEEDS} \
    --mlm-epochs ${MLM_EPOCHS} \
    --out-dir ${RESULTS_ROOT:-results}/dapt_baseline
"
echo "[$(date)] DAPT/TAPT baseline ${PAIR} done"
