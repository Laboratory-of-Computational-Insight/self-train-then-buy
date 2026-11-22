#!/bin/bash
# ============================================================================
# Re-label all four datasets with LLaMA-3-8B-Instruct, output layer in FP32 (src/2_teachers/llama3_label.py --fp32-head).
# Why: the stored LLaMA-3 votes come from a bf16 head (logits on a 0.125 grid; ~150 distinct vote values per dataset;
# see ACL_Paper_ARR_Aug2026/camera_ready/03_PLAN_CHECKS_2026-10-31.md). This run measures whether that rounding
# changes anything. Same prompts, demonstrations, inputs and batch as the original relabel (job_llama3_relabel.sh).
#   task 0 davidson  1 hateval  2 hatexplain  3 toxigen
# Runs at low priority (--nice) so it never delays the committed OLMo runs.
# SUBMIT (from a LOGIN node, repo root):   sbatch jobs/label_llama3_fp32_head.sh
# Afterwards (CPU): compare with the stored bf16 votes before anything downstream uses them.
# ============================================================================
#SBATCH --job-name=l3_fp32
#SBATCH --output=jobs/logs/l3fp32_%A_%a.out
#SBATCH --error=jobs/logs/l3fp32_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-3%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --nice=100
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
L3=<llama3-repo>          # the Meta llama3 package + weights
CKPT=${L3}/Meta-Llama-3-8B-Instruct
DSETS=(davidson hateval hatexplain toxigen)
i=${SLURM_ARRAY_TASK_ID:-0}
DS=${DSETS[$i]}
OUT=labeling/llama3_relabel_fp32head/${DS}_llama3.csv

echo "[$(date)] llama3 fp32-head relabel task ${i}: ${DS} on $(hostname)"
if [ -e "${ROOT}/${OUT}" ]; then echo "already done: ${OUT}"; exit 0; fi

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export export PYTHONPATH=${L3}:\$PYTHONPATH
  export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
  torchrun --nproc_per_node 1 --master_port $((29600 + i)) src/2_teachers/llama3_label.py \
    --ckpt_dir ${CKPT} --tokenizer_path ${CKPT}/tokenizer.model \
    --dataset ${DS} --batch 4 --max_seq_len 768 --fp32-head --out ${OUT}
"
echo "[$(date)] llama3 fp32-head relabel task ${i} done"
