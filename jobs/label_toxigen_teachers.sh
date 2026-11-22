#!/bin/bash
# ============================================================================
# Teacher-label ToxiGen (annotated train+test, 9,780 unique texts) with all four teachers — EACL camera-ready
# commitment (ToxiGen + Dolma leakage check). Same 10 prompts + few-shot + 0/1-token extraction as the main runs;
# each teacher uses the exact labeller that produced its main-dataset labels.
#   task 0: OLMo-7B-0724   task 1: LLaMA-3-8B-Instruct   task 2: OLMo-1B-0724   task 3: Gemma-2-9B-it (4-bit)
# Labels every text; the hate threshold and the Dolma-overlap exclusions are applied afterwards, not here.
#
# Prereq (done 2026-10-31): python3 src/1_data/prepare_toxigen.py  -> data/full/toxigen_annotated.csv
# SUBMIT (from a LOGIN node, repo root):   sbatch jobs/label_toxigen_teachers.sh
# Throttled to 2 GPUs (%2) so it shares the partition with job_olmo_relabel.sh. A task whose output exists is skipped.
# ============================================================================
#SBATCH --job-name=toxigen_relabel
#SBATCH --output=jobs/logs/toxigen_relabel_%A_%a.out
#SBATCH --error=jobs/logs/toxigen_relabel_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-3%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
MODELS=<models-dir>
L3=<llama3-repo>          # the Meta llama3 package + weights
CKPT=${L3}/Meta-Llama-3-8B-Instruct
i=${SLURM_ARRAY_TASK_ID:-0}
TAGS=(olmo7b llama3 olmo1b gemma)
TAG=${TAGS[$i]}
OUT=data/full/toxigen_votes/toxigen_${TAG}.csv

case ${TAG} in
  olmo7b) CMD="python -u src/2_teachers/olmo_label.py --model ${MODELS}/OLMo-7B-0724-hf --tag olmo7b --dataset toxigen --batch 16 --out ${OUT}" ;;
  olmo1b) CMD="python -u src/2_teachers/olmo_label.py --model ${MODELS}/OLMo-1B-0724-hf --tag olmo1b --dataset toxigen --batch 32 --out ${OUT}" ;;
  llama3) CMD="PYTHONPATH=${L3}:\$PYTHONPATH \
               torchrun --nproc_per_node 1 --master_port $((29517 + i)) src/2_teachers/llama3_label.py \
               --ckpt_dir ${CKPT} --tokenizer_path ${CKPT}/tokenizer.model \
               --dataset toxigen --batch 4 --max_seq_len 768 --out ${OUT}" ;;
  gemma)  CMD="\
               python -u src/2_teachers/chat_messages.py --model ${MODELS}/gemma-2-9b-it --dataset toxigen --batch 4 --out ${OUT}" ;;
esac

echo "[$(date)] toxigen relabel task ${i}: ${TAG} on $(hostname)"
if [ -e "${ROOT}/${OUT}" ]; then echo "already done: ${OUT}"; exit 0; fi

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
  mkdir -p data/full/toxigen_votes
  ${CMD}
"
echo "[$(date)] toxigen relabel task ${i} (${TAG}) done"
