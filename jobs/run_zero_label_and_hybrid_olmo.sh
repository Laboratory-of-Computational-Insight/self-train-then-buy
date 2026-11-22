#!/bin/bash
# ============================================================================
# BERT runs with an OLMo teacher — the committed "weaker teachers" experiment. Same driver, splits, seeds, tau and
# budgets as the LLaMA-3 / Gemma grids (job_free_recovery_gemma.sh); results go to a NEW directory (run27).
#
# REDUCED ARM SET (GPU budget: the full Gemma grid took 10-33 h per transfer):
#   pure ST    : jsd_agree (agreement self-training), llama_conf (= distillation from this teacher)
#                [bert_conf is teacher-independent -> already in the LLaMA grid; random pure-ST control dropped]
#   hybrid     : llama_conf phase-1, then AL by jsd (committee; runs first by design), random (the fixed rule),
#                llama_entropy (teacher entropy = the rule that sets the LLaMA envelope on every transfer)
# GATE: a transfer whose target pool has < 10 examples passing tau=.85 under this teacher is SKIPPED (no
#   pseudo-labels to train on; the hybrid would equal label-only). Counts from <TAG>raw_pool_tau85.json.
#
#   sbatch --export=ALL,TAG=olmo7bi jobs/run_zero_label_and_hybrid_olmo.sh     (normally via submit_olmo_bert_chain.sh)
# Restart-safe: the driver skips finished arms and reuses cached phase-1 outputs.
# ============================================================================
#SBATCH --job-name=fr_olmo
#SBATCH --output=jobs/logs/fr_olmo_%A_%a.out
#SBATCH --error=jobs/logs/fr_olmo_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TAG=${TAG:?set TAG, e.g. sbatch --export=ALL,TAG=olmo7bi}
LAB=${TAG}raw
PAIRS=(davidson_to_hateval davidson_to_hatexplain hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
TARGET=${PAIR#*_to_}
echo "[$(date)] free-recovery OLMo (LABELER=${LAB}) task ${SLURM_ARRAY_TASK_ID} -> ${PAIR} on $(hostname)"

N=$(python3 -c "import json; print(json.load(open('${ROOT}/data/full/${LAB}_pool_tau85.json'))['${TARGET}'])")
if [ "${N}" -lt 10 ]; then
  echo "SKIP ${PAIR}: only ${N} ${TARGET} pool examples pass tau=.85 under ${TAG} -> no pseudo-labels (hybrid = label-only)"
  exit 0
fi
echo "${N} ${TARGET} pool examples pass tau=.85"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export LABELER=${LAB}
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
  python -u src/3_adaptation/run_zero_label_and_hybrid.py --pair ${PAIR} \
    --tau 0.85 --K 6 --b 200 --Kal 10 --seeds 42 43 44 \
    --pure-arms jsd_agree llama_conf \
    --hybrid-st-arms llama_conf \
    --al-arms jsd random llama_entropy \
    --out-dir results/zero_label_and_hybrid/${LAB}
"
echo "[$(date)] free-recovery OLMo ${PAIR} done"
