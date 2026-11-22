#!/bin/bash
# ============================================================================
# OFFICIAL-HATEVAL BASELINE COMPARISON  (ACL ARR Aug-2026 submission)
#
# Produces the one row we cannot compute on CPU: the LLaMA->BERT distillation arm
# (the paper's zero-human-label "free" policy) scored on the OFFICIAL SemEval-2019
# HatEval test partition, so it can be placed beside published prior work.
#
# WHY ONLY HATEVAL
#   HatEval ships natively-binary labels, so no binarization choice can diverge between
#   papers, and both Bose et al. (2021) and Antypas & Camacho-Collados (2023) evaluate on
#   its official test partition. Our HatEval splits are a 2,000/5,000/2,000 re-split carved
#   from the official TRAIN partition, so the official TEST partition is unseen by us
#   (verified: 0 text overlap with our adaptation pool). Davidson and HateXplain differ
#   across papers by 25-58 points of class prior and are permanently incomparable.
#
# THE TARGET TABLE (all rows: official HatEval test, ZERO purchased human labels)
#   Bose 2021   HateBERT, no adaptation ................ 51.3   [published]
#   Bose 2021   HateBERT + MLM-on-target (best UDA) ..... 51.4   [published]
#   Bose 2021   PBLM / PERL / HATN / AAD ............... 49.9-50.4 [published]
#   Antypas 2023  BERT davidson->hateval ................ 55     [published]
#   OURS  source-only BERT (davidson->hateval) ......... 52.5   [done, CPU]
#   OURS  source-only BERT (hatexplain->hateval) ....... 45.8   [done, CPU]
#   OURS  raw LLaMA-3 teacher .......................... 65.8   [done, CPU]
#   OURS  LLaMA->BERT distillation ..................... <-- THIS JOB
#
# CORRECTNESS GATE (enforced inside the script)
#   The distillation's AUC on OUR OWN test split must reproduce the published free-arm
#   value (davidson_to_hateval 0.771, hatexplain_to_hateval 0.767, tol 0.010). If it does
#   not, the run is marked FAILED and its official-split number must not be used.
#
# SUBMIT (from login node):   sbatch jobs/run_official_hateval_zero_label.sh
# Restart-safe: one JSON per (pair, seed); re-submitting skips completed cells.
# ============================================================================
#SBATCH --job-name=off_hateval
#SBATCH --output=jobs/logs/off_hateval_%A_%a.out
#SBATCH --error=jobs/logs/off_hateval_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-1%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
LAB="${LAB:-llama3raw}"                 # the FREE raw 10-vote signal the paper reports
SEEDS="${SEEDS:-42 43 44}"
TAU="${TAU:-0.85}"

# only HatEval-target pairs can be scored on the official partition
PAIRS=(davidson_to_hateval hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}

echo "[$(date)] official-hateval baseline | LABELER=${LAB} tau=${TAU} seeds='${SEEDS}'"
echo "[$(date)] task ${SLURM_ARRAY_TASK_ID} -> ${PAIR} on $(hostname)"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export LABELER=${LAB}
  python -u src/4_baselines/official_hateval_zero_label.py \
    --pair ${PAIR} \
    --tau ${TAU} \
    --seeds ${SEEDS} \
    --out-dir ${RESULTS_ROOT:-results}/official_hateval
"
echo "[$(date)] official-hateval baseline ${PAIR} done"
