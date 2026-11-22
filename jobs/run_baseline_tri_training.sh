#!/bin/bash
# ============================================================================
# CLASSIC TRI-TRAINING BASELINE
#   Zhou & Li (2005), re-evaluated by Ruder & Plank, ACL 2018,
#   "Strong Baselines for Neural Semi-supervised Learning under Domain Shift" (178 citations)
#
# WHY IT IS IN THIS PAPER (the scientific reason, not just "another baseline")
#   Tri-training pseudo-labels an unlabeled target example exactly when two of three models
#   AGREE on it. That is structurally the SAME mechanism as this paper's agreement arms --
#   but with NO LLM. It therefore isolates the question our whole framework turns on:
#
#       is the gain from AGREEMENT-AS-A-MECHANISM, or from the LLM's external knowledge?
#
#   If tri-training (agreement, no LLM) lands with DAPT and no-adaptation at ~51, while
#   LLaMA-agreement reaches ~57, then the mechanism is not agreement -- it is the teacher.
#   No adversarial baseline can answer that question; this one can.
#
# ALSO: it is NOT one of PBLM/PERL/HATN/AAD, which Bose et al. already published as failures
# on this exact dataset family, so it cannot be dismissed as re-running known negatives.
#
# TWO CONTROLS THE ORIGINAL PAPER DOES NOT REPORT (both emitted by the script)
#   * round-0 three-model ensemble  -> separates ENSEMBLING gain from ADAPTATION gain.
#     (Ruder & Plank compare a 3-model system to a 1-model baseline; we do not.)
#   * per-round pairwise agreement  -> if three BERT fine-tunes collapse to near-identical
#     predictors, tri-training degenerates into ensemble self-training. We log it so the
#     mechanism is auditable instead of assumed.
#
# ZERO TARGET LABELS: pseudo-labels come only from source-trained model agreement. No
# thresholding, no model selection, no early stopping on target.
#
# SUBMIT: sbatch jobs/run_baseline_tri_training.sh     Restart-safe (one JSON per pair,seed).
# RUN THE CANARY FIRST: sbatch slurm/job_tritrain_smoke.sh
# ============================================================================
#SBATCH --job-name=tritrain
#SBATCH --output=jobs/logs/tritrain_%A_%a.out
#SBATCH --error=jobs/logs/tritrain_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
ROUNDS="${ROUNDS:-3}"
SEEDS="${SEEDS:-42 43 44}"

# HatEval-target pairs first: they are the only ones with a published comparison point.
PAIRS=(davidson_to_hateval hatexplain_to_hateval davidson_to_hatexplain \
       hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson)
P=${PAIRS[$SLURM_ARRAY_TASK_ID]}

echo "[$(date)] tri-training -> ${P} (R=${ROUNDS}, seeds='${SEEDS}') on $(hostname)"
apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e; cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LABELER=llama3raw
  python -u src/4_baselines/tri_training.py \
    --pair ${P} --seeds ${SEEDS} --rounds ${ROUNDS} \
    --out-dir results/baselines/tri_training
"
echo "[$(date)] tri-training ${P} done"
