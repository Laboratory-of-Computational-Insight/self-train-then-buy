#!/bin/bash
# ============================================================================
# ToxiGen adaptation runs (EACL commitment 13): source BERT (Davidson / HatEval / HateXplain) -> ToxiGen, on the
# Dolma-clean split (pool 8,012, test 880). Submitted 2 Nov 2026 before Gal's week away, as a WRAPPER:
# sbatch copies only this file at submission, so the actual work lives in jobs/run_toxigen_target_task.sh, which is
# read at RUN time (written and smoke-tested after submission). Each array task = one (source, teacher) cell:
#   0-2  LLaMA-3      x davidson, hateval, hatexplain
#   3-5  OLMo-7B-I    x ...
#   6-8  OLMo-1B-I    x ...
#   9-11 label-only   x ...
# SUBMIT (login node, repo root):  sbatch --dependency=afterany:16682 jobs/run_toxigen_target.sh
# ============================================================================
#SBATCH --job-name=tox_adapt
#SBATCH --output=jobs/logs/tox_adapt_%A_%a.out
#SBATCH --error=jobs/logs/tox_adapt_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-11%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --requeue
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
BODY=jobs/run_toxigen_target_task.sh
echo "[$(date)] tox_adapt task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
if [ ! -f "$BODY" ] || grep -q "^# NOT READY" "$BODY"; then echo "task body not ready: $BODY"; exit 3; fi
bash "$BODY" "${SLURM_ARRAY_TASK_ID}"
