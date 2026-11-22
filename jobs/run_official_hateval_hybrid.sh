#!/bin/bash
# ============================================================================
# HYBRID (self-train-then-buy) ON THE OFFICIAL HATEVAL TEST PARTITION
#
# Requested by the supervisor: the paper's headline result is the hybrid
# (~.899 mean AUC at 2,000 labels with the fixed random-acquisition rule), but that
# number is measured only on our own 2,000/5,000/2,000 re-split of HatEval, which we
# carved out of the official TRAIN partition. This job re-runs the hybrid and scores
# EVERY budget point on the official test partition as well as on ours, so the headline
# can be checked on the standard benchmark.
#
# THIS IS AN EXTERNAL-VALIDITY CHECK ON OUR OWN CLAIM, NOT A PRIOR-WORK COMPARISON.
# No cross-dataset hate-speech study we are aware of purchases target labels, so the
# paid-budget rows have no published counterpart at any budget. Stated in the paper.
#
# VALID BECAUSE our HatEval splits come from the official TRAIN partition, so the
# official TEST partition is unseen (verified: zero text overlap with our pool).
#
# FIDELITY: phase 1 is hybrid_stphase_run25.phase1_llama unchanged; phase 2 reproduces
# hybrid_stphase_run25.phase2 exactly (same acquisition scoring, same gold-overrides-
# pseudo-by-pool-position rule, same retrain-from-M0 each round) with the official test
# set additionally scored each round. Gated on phase 1 reproducing the published
# free-arm AUC (.771 / .767).
#
# ARM: 'random' is the paper's fixed-rule headline (.899). Override with ARM=jsd to get
# the committee rule as well.
#
# SUBMIT: sbatch jobs/run_official_hateval_hybrid.sh    Restart-safe (one JSON per cell).
# ============================================================================
#SBATCH --job-name=hyb_official
#SBATCH --output=jobs/logs/hyb_official_%A_%a.out
#SBATCH --error=jobs/logs/hyb_official_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-1%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --requeue

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
ARM="${ARM:-jsd}"
B="${B:-200}"; KAL="${KAL:-10}"
SEEDS="${SEEDS:-42 43 44}"

# only HatEval-target pairs can be scored on the official partition
PAIRS=(davidson_to_hateval hatexplain_to_hateval)
P=${PAIRS[$SLURM_ARRAY_TASK_ID]}

echo "[$(date)] hybrid on OFFICIAL HatEval -> ${P} arm=${ARM} b=${B} Kal=${KAL} on $(hostname)"
apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e; cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LABELER=llama3raw
  python -u src/4_baselines/official_hateval_hybrid.py \
    --pair ${P} --al-arm ${ARM} --b ${B} --Kal ${KAL} --seeds ${SEEDS} \
    --out-dir results/official_hateval/hybrid
"
echo "[$(date)] hybrid official ${P} done"
