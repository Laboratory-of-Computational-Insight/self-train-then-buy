#!/bin/bash
# ============================================================================
# NIGHT-25 · TRUE-FREE RECOVERY (self-training + hybrid) on the genuinely label-free LLaMA signal.
# ONE driver, ONE folder. Phase-1 (self-training) is computed ONCE per arm and reused as BOTH the
# pure-ST result AND the hybrid's phase-1 start (Gal's efficiency point). BERT M0 = source-trained,
# applied cross-domain (UNCHANGED); only the LLaMA q differs (raw 10-vote mean vs the paper's in-domain LR).
#
#   Pure ST arms      : jsd_agree, bert_conf, random         (jsd_agree also feeds the hybrid)
#   Hybrid phase-1    : jsd_agree, llama_conf (= "ST with q" = LLaMA distillation)
#   Hybrid phase-2 AL : jsd, kld, bert_entropy, random, random_matched   (jsd runs first -> schedule for random_matched)
#   Budget            : b=200 x Kal=10  ->  gold = 200..2000
#
#   LAB=llama3raw (default) = FREE (raw mean).   LAB=llama3 = calibrated control (latest votes, in-domain LR).
#
# Produce inputs first (login):  python3 src/2_teachers/build_llama3_scores.py
# SUBMIT (login):                sbatch jobs/run_zero_label_and_hybrid_llama3.sh
#   calibrated control:          sbatch --export=ALL,LAB=llama3 jobs/run_zero_label_and_hybrid_llama3.sh
# Restart-safe: re-submitting resumes (per-arm skip). If a large pair spills past the wall clock, just re-submit.
# ============================================================================
#SBATCH --job-name=n25_free_rec
#SBATCH --output=jobs/logs/n25freerec_%A_%a.out
#SBATCH --error=jobs/logs/n25freerec_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
LAB="${LAB:-llama3raw}"
B="${B:-200}"; KAL="${KAL:-10}"      # default fine grid (200..2000). FAST tomorrow: B=400 KAL=5 (400..2000, ~half the trains).
PAIRS=(davidson_to_hateval davidson_to_hatexplain hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
echo "[$(date)] n25 FREE-RECOVERY (LABELER=${LAB}, b=${B} Kal=${KAL}) task ${SLURM_ARRAY_TASK_ID} -> ${PAIR} on $(hostname)"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export LABELER=${LAB}
  python -u src/3_adaptation/run_zero_label_and_hybrid.py --pair ${PAIR} \
    --tau 0.85 --K 6 --b ${B} --Kal ${KAL} --seeds 42 43 44 \
    --pure-arms jsd_agree bert_conf random llama_conf \
    --hybrid-st-arms jsd_agree llama_conf \
    --al-arms jsd kld bert_entropy random random_matched \
    --out-dir ${RESULTS_ROOT:-results/run25}/free_recovery/${LAB}
"
echo "[$(date)] n25 FREE-RECOVERY ${PAIR} done"
