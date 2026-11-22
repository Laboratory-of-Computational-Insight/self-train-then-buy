#!/bin/bash
# ============================================================================
# NIGHT-25 · PURE ACTIVE LEARNING -> 2000 (Dan 2026-07-23: extend the paid trend to 2000).
# Buys gold in b=100 steps for K=20 rounds  ->  n_labeled = 100..2000 (step 100), from M0 (no pseudo).
# Criteria: jsd (2-model disagreement) / random (the "only-random" free-of-signal baseline) /
#           bert_entropy (single-model vanilla control).
# FRESH out-dir al_2000 (full 0..2000; al_1000 stays untouched at 0..1000).
# Error bars: seeds 42 43 44 (seed std)  +  --save-preds (per-(criterion,budget) test preds -> bootstrap CI).
# SUBMIT (login): sbatch jobs/run_label_only.sh
# ============================================================================
#SBATCH --job-name=n25_al2k
#SBATCH --output=jobs/logs/n25al2k_%A_%a.out
#SBATCH --error=jobs/logs/n25al2k_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:00:00

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PAIRS=(davidson_to_hateval davidson_to_hatexplain hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
echo "[$(date)] n25 AL->2000 ${SLURM_ARRAY_TASK_ID} -> ${PAIR} on $(hostname)"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  python -u src/3_adaptation/run_label_only.py --pair ${PAIR} --concept al \
    --seeds 42 43 44 --K 20 --b 100 --criteria jsd random bert_entropy --save-preds \
    --out-dir ${RESULTS_ROOT:-results/run25}/al_2000
"
echo "[$(date)] n25 AL->2000 ${PAIR} done"
