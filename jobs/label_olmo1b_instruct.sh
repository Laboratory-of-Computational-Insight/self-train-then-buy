#!/bin/bash
# ============================================================================
# Teacher-label all four datasets with OLMo-1B-0724-Instruct ("olmo1bi", hamishivi/OLMo-1B-0724-Instruct-hf: OLMo-1B-0724 + SFT + DPO) — the weak
# instruct teacher (decision 1 Nov: instruct models only). Same Dolma 1.7 pretraining and SFT+DPO recipe as olmo7bi (OLMo-7B-0724-Instruct).
# src/2_teachers/olmo_label.py detects the chat template and uses Gemma's exact message list through it
# (system folded into the first user turn; answer token read right after '<|assistant|>\n').
#   task 0: davidson   1: hateval   2: hatexplain   3: toxigen
#
# Prereq (done 2026-11-02): weights in <models-dir>/OLMo-1B-0724-Instruct-hf
# SUBMIT (from a LOGIN node, repo root):   sbatch jobs/label_olmo1b_instruct.sh   (normally via: bash slurm/submit_olmo1bi_chain.sh)
# AFTERWARDS:  python3 src/2_teachers/build_olmo_scores.py --tag olmo1bi
# Restart-safe: a task whose output exists is skipped; an interrupted task resumes from <out>.partial.npz.
# ============================================================================
#SBATCH --job-name=olmo1bi_relabel
#SBATCH --output=jobs/logs/olmo1bi_relabel_%A_%a.out
#SBATCH --error=jobs/logs/olmo1bi_relabel_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-3%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
MODEL=<models-dir>/OLMo-1B-0724-Instruct-hf
DSETS=(davidson hateval hatexplain toxigen)
i=${SLURM_ARRAY_TASK_ID:-0}
DS=${DSETS[$i]}
if [ "${DS}" = toxigen ]; then OUT=data/full/toxigen_votes/toxigen_olmo1bi.csv; else OUT=labeling/olmo_relabel/${DS}_olmo1bi.csv; fi

echo "[$(date)] olmo1bi relabel task ${i}: ${DS} on $(hostname)  model=${MODEL}"
test -e "${MODEL}/config.json" || { echo "MODEL path not found: ${MODEL}"; exit 2; }
if [ -e "${ROOT}/${OUT}" ]; then echo "already done: ${OUT}"; exit 0; fi

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
  python -u src/2_teachers/olmo_label.py --model ${MODEL} --tag olmo1bi --dataset ${DS} --batch 16 --out ${OUT}
"
echo "[$(date)] olmo1bi relabel task ${i} done"
