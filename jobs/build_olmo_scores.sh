#!/bin/bash
# ============================================================================
# CPU step between OLMo labelling and the BERT runs: build the raw-teacher signal files for one tag and write the
# tau=.85 pool-pass counts that job_free_recovery_olmo.sh gates on. Submitted by slurm/submit_olmo_bert_chain.sh.
#   sbatch --export=ALL,TAG=olmo7bi jobs/build_olmo_scores.sh
# ============================================================================
#SBATCH --job-name=olmo_build
#SBATCH --output=jobs/logs/olmo_build_%j.out
#SBATCH --error=jobs/logs/olmo_build_%j.err
#SBATCH --partition=<your-partition>
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TAG=${TAG:?set TAG, e.g. sbatch --export=ALL,TAG=olmo7bi}
echo "[$(date)] build ${TAG}raw signals on $(hostname)"
apptainer exec --bind <data-root> "$IMAGE" bash -c "cd ${ROOT} && python3 -u src/2_teachers/build_olmo_scores.py --tag ${TAG} --in-dir ${IN_DIR:-labeling/olmo_relabel}"
echo "[$(date)] build ${TAG} done"
