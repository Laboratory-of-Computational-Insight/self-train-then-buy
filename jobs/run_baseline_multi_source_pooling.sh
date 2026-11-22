#!/bin/bash
# ============================================================================
# MULTI-SOURCE POOLING BASELINE = Antypas & Camacho-Collados (2023)'s ACTUAL METHOD.
#
# Our paper compares against Antypas's PROTOCOL (source-only transfer) but never against his
# CONTRIBUTION, which is dataset pooling: "combining hate speech detection datasets can
# contribute to the development of robust hate speech detection models. This robustness holds
# even when controlling by data size and compared with the best individual datasets."
# Karan & Snajder (2018, ALW2) report the same effect on hate speech independently.
#
# Leave-one-dataset-out: for target T, train on the pooled train splits of the other two.
# Uses NO target information at all -- not labels, not even the unlabeled pool -- so it is a
# strictly domain-generalization baseline, seeing LESS than our zero-label arms. Stated as such.
#
# Two variants, because Antypas's claim is specifically that pooling wins at matched size:
#   pooled_full    : all rows from both source corpora
#   pooled_matched : subsampled to the size of the larger single corpus (his size control)
#
# SUBMIT: sbatch jobs/run_baseline_multi_source_pooling.sh      Restart-safe (one JSON per target,seed).
# ============================================================================
#SBATCH --job-name=pooled_base
#SBATCH --output=jobs/logs/pooled_%A_%a.out
#SBATCH --error=jobs/logs/pooled_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-2%1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TARGETS=(davidson hateval hatexplain)
T=${TARGETS[$SLURM_ARRAY_TASK_ID]}
echo "[$(date)] pooled baseline -> target ${T} on $(hostname)"
apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e; cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LABELER=llama3raw
  python -u src/4_baselines/multi_source_pooling.py --target ${T} --seeds 42 43 44 \
    --out-dir results/baselines/multi_source_pooling
"
echo "[$(date)] pooled baseline ${T} done"
