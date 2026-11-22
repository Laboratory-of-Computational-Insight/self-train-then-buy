#!/bin/bash
# ============================================================================
# Teacher-label all four datasets with OLMo-7B-0724-Instruct ("olmo7bi") — the intermediate rung of the
# teacher ladder (OLMo base ≈ chance; LLaMA-3 / Gemma-2 strong). Same Dolma pretraining as OLMo-7B-0724 base.
# src/2_teachers/olmo_label.py detects the chat template and uses Gemma's exact message list through it
# (system folded into the first user turn; answer token read right after '<|assistant|>\n').
#   task 0: davidson   1: hateval   2: hatexplain   3: toxigen
#
# Prereq (done 2026-10-31): weights in <models-dir>/OLMo-7B-0724-Instruct-hf
# SUBMIT (from a LOGIN node, repo root):   sbatch jobs/label_olmo7b_instruct.sh
# AFTERWARDS:  python3 src/2_teachers/build_olmo_scores.py --tag olmo7bi
# Restart-safe: a task whose output exists is skipped; an interrupted task resumes from <out>.partial.npz.
# ============================================================================
#SBATCH --job-name=olmo7bi_relabel
#SBATCH --output=jobs/logs/olmo7bi_relabel_%A_%a.out
#SBATCH --error=jobs/logs/olmo7bi_relabel_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-3%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
MODEL=<models-dir>/OLMo-7B-0724-Instruct-hf
DSETS=(davidson hateval hatexplain toxigen)
i=${SLURM_ARRAY_TASK_ID:-0}
DS=${DSETS[$i]}
if [ "${DS}" = toxigen ]; then OUT=data/full/toxigen_votes/toxigen_olmo7bi.csv; else OUT=labeling/olmo_relabel/${DS}_olmo7bi.csv; fi

echo "[$(date)] olmo7bi relabel task ${i}: ${DS} on $(hostname)  model=${MODEL}"
test -e "${MODEL}/config.json" || { echo "MODEL path not found: ${MODEL}"; exit 2; }
if [ -e "${ROOT}/${OUT}" ]; then echo "already done: ${OUT}"; exit 0; fi

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
  python -u src/2_teachers/olmo_label.py --model ${MODEL} --tag olmo7bi --dataset ${DS} --batch 16 --out ${OUT}
"
echo "[$(date)] olmo7bi relabel task ${i} done"
