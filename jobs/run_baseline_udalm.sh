#!/bin/bash
# ============================================================================
# UDALM BASELINE -- Karouzos, Paraskevopoulos & Potamianos (2021), NAACL-HLT.
# "UDALM: Unsupervised Domain Adaptation through Language Modeling"
#
# The strongest published member of the ONE domain-adaptation family shown to work on this
# dataset family. Bose et al. (2021/2022) found MLM-on-target was the only method beating
# no-adaptation (PBLM/PERL/HATN/AAD all UNDERPERFORMED); UDALM is the peer-reviewed answer
# that says do it JOINTLY rather than sequentially, and reports 91.74% on the 12 Amazon
# pairs (+1.11 abs over prior SOTA). The same paper reports domain-ADVERSARIAL training
# performing WORSE than source-only BERT -- which is why we cite that family rather than
# re-run it.
#
# PUBLISHED HYPERPARAMETERS, REPRODUCED (not guessed):
#   L = lambda*L_CLF(source) + (1-lambda)*L_MLM(target),  lambda = n/(n+m) from the mixed batch
#   mixed batch 36 = 4 source + 32 target  ->  lambda = 1/9   (MLM-dominated, by design)
#   stage 1 DPT: batch 8, 3 epochs;  stage 2: 10 epochs, AdamW lr 1e-5
#   early stopping on the MIXED LOSS -- which needs no target labels
#
# ZERO TARGET LABELS ANYWHERE, INCLUDING MODEL SELECTION. Verified: the CE half of the
# stopping criterion uses SOURCE dev labels; the MLM half uses none.
#
# SUBMIT: sbatch jobs/run_baseline_udalm.sh    Restart-safe (one JSON per pair,seed).
# ============================================================================
#SBATCH --job-name=udalm_base
#SBATCH --output=jobs/logs/udalm_%A_%a.out
#SBATCH --error=jobs/logs/udalm_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PAIRS=(davidson_to_hateval hatexplain_to_hateval davidson_to_hatexplain \
       hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson)
P=${PAIRS[$SLURM_ARRAY_TASK_ID]}
echo "[$(date)] UDALM -> ${P} on $(hostname)"
apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e; cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LABELER=llama3raw
  python -u src/4_baselines/udalm.py --pair ${P} --seeds 42 43 44 \
    --out-dir results/baselines/udalm
"
echo "[$(date)] UDALM ${P} done"
