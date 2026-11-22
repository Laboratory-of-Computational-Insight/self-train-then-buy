#!/bin/bash
# ============================================================================
# LABEL-ONLY AL with SINGLE-MODEL LLM-ENTROPY acquisition ("BERT on LLaMA-chosen paid samples")
#
# Buy human labels for the examples the TEACHER is least certain about (highest binary entropy
# of the LLaMA-3 probability), then train BERT from M0 on those GOLD labels ONLY -- no
# pseudo-labels, no distillation, no BERT signal in the rule, no committee.
#
# Completes the paid-table acquisition ablation:
#   single-model BERT (bert_entropy) | single-model LLM (this) | committee (jsd/kld) | random
# If this matches the committee, the second model is not needed for acquisition.
#
# Budgets are computed directly rather than by replaying rounds. That is EXACT here, not an
# approximation: llama_entropy ignores the BERT predictions, so the acquisition score is fixed
# and the accumulated set after k rounds equals argsort(-score)[:k*b] in the same order; with
# train_bert's random_state=seed shuffle this yields an identical model. The script refuses any
# criterion for which this does not hold.
#
# SUBMIT: sbatch jobs/run_label_only_oneshot.sh          Restart-safe (one JSON per pair,seed).
# ============================================================================
#SBATCH --job-name=al_llama_ent
#SBATCH --output=jobs/logs/al_llama_ent_%A_%a.out
#SBATCH --error=jobs/logs/al_llama_ent_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CRIT="${CRIT:-llama_entropy}"
BUDGETS="${BUDGETS:-200 1000 2000}"
SEEDS="${SEEDS:-42 43 44}"
PAIRS=(davidson_to_hateval hatexplain_to_hateval davidson_to_hatexplain \
       hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson)
P=${PAIRS[$SLURM_ARRAY_TASK_ID]}
echo "[$(date)] label-only AL ${CRIT} -> ${P} budgets='${BUDGETS}' on $(hostname)"
apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e; cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LABELER=llama3raw
  python -u src/3_adaptation/run_label_only_oneshot.py --pair ${P} \
    --criterion ${CRIT} --budgets ${BUDGETS} --seeds ${SEEDS} \
    --out-dir results/label_only/oneshot
"
echo "[$(date)] al ${CRIT} ${P} done"
