#!/bin/bash
# ============================================================================
# TAL'S ASK · hybrid with phase-1 = LLaMA distillation (llama_conf) and
# phase-2 acquisition = LLAMA ENTROPY H(q) — teacher uncertainty over the raw
# 10-vote mean. Completes the acquisition ablation: single-model BERT
# (bert_entropy) vs single-model LLM (this) vs committee (jsd/kld) vs random.
#
# IDENTICAL harness/knobs to the vanilla run25 run (same driver, same
# LABELER=llama3raw signal, same b=200 x Kal=10 -> 200..2000, same seeds, SAME
# out-dir): only the phase-2 ranking changes, so any difference is attributable
# to the acquisition rule alone. NOTE: the teacher is frozen, so this ranking is
# STATIC — the arm buys down one fixed list, no re-ranking between rounds.
#
# Reuses the run25 results dir: phase-1 llama_conf is loaded from p1cache
# (verified present: 36/36 files) and the prepended jsd reference arm is skipped
# from the existing JSONs — only llama_conf__llama_entropy actually trains
# (3 seeds x 10 rounds per pair, ~1.5-2.5 h/task).
#
# SUBMIT (login):  sbatch jobs/run_hybrid_teacher_entropy.sh
# Restart-safe: re-submitting resumes (per-arm skip).
# Afterwards (login, repo root):
#   python3 scripts/analyze_free_recovery.py --out-dir results/zero_label_and_hybrid/llama3raw
# ============================================================================
#SBATCH --job-name=hyb_lent
#SBATCH --output=jobs/logs/hyblent_%A_%a.out
#SBATCH --error=jobs/logs/hyblent_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
LAB="${LAB:-llama3raw}"
B="${B:-200}"; KAL="${KAL:-10}"
PAIRS=(davidson_to_hateval davidson_to_hatexplain hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
echo "[$(date)] hybrid llama_entropy (LABELER=${LAB}, b=${B} Kal=${KAL}) task ${SLURM_ARRAY_TASK_ID} -> ${PAIR} on $(hostname)"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export LABELER=${LAB}
  python -u src/3_adaptation/run_zero_label_and_hybrid.py --pair ${PAIR} \
    --tau 0.85 --K 6 --b ${B} --Kal ${KAL} --seeds 42 43 44 \
    --pure-arms \
    --hybrid-st-arms llama_conf \
    --al-arms llama_entropy \
    --out-dir ${RESULTS_ROOT:-results/run25}/free_recovery/${LAB}
"
echo "[$(date)] hybrid llama_entropy ${PAIR} done"
