#!/bin/bash
# ============================================================================
# LABEL-ONLY (pure AL) JSD on the CORRECTED raw LLaMA signal.
#
# WHY THIS EXISTS
#   The label-only committee/JSD numbers in the paper come from the July-24 run
#   (results/label_only/round_by_round), which was launched WITHOUT exporting
#   LABELER and therefore scored acquisition with the default 'llama' signal --
#   the logistic combiner fit on target-TRAIN gold. Every other LLaMA number in
#   the paper uses the raw ten-vote mean (LABELER=llama3raw). This job redoes the
#   label-only JSD arm on the corrected signal so the whole paper is one signal.
#
#   It must use pure_loops (round-by-round) rather than the one-shot
#   al_llama_entropy_baseline.py: the JSD score depends on p_bert, which changes
#   after every purchase, so budgets are NOT independent and the one-shot
#   shortcut would be wrong (that script correctly refuses jsd).
#
# COST
#   6 pairs x 3 seeds x K rounds of retraining. With K=10/b=200 that is 180
#   trainings (~1.5-2.5 h wall at 2 concurrent tasks); K=20/b=100 doubles it and
#   matches the original grid exactly. Default below is K=10 b=200, which lines
#   up with the hybrid's 200-label increments and is the cheaper option.
#
# SUBMIT (from the repo root, on the login node):
#   sbatch jobs/run_label_only_committee.sh                 # K=10 b=200 (default, ~2 h)
#   K=20 B=100 sbatch jobs/run_label_only_committee.sh      # exact original grid (~4 h)
#
# VERIFY WHEN DONE:
#   python3 scripts/verify_al_jsd_raw.py
# ============================================================================
#SBATCH --job-name=al_jsd_raw
#SBATCH --output=jobs/logs/al_jsd_raw_%A_%a.out
#SBATCH --error=jobs/logs/al_jsd_raw_%A_%a.err
#SBATCH --partition=<your-partition>
#SBATCH --array=0-5%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:00:00

set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"

PAIRS=(davidson_to_hateval davidson_to_hatexplain hateval_to_davidson hateval_to_hatexplain hatexplain_to_davidson hatexplain_to_hateval)
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
K="${K:-10}"          # acquisition rounds
B="${B:-200}"         # gold labels per round  -> budgets B, 2B, ..., K*B
OUT="${OUT:-results/label_only/committee}"

echo "[$(date)] label-only JSD (RAW signal) task ${SLURM_ARRAY_TASK_ID} -> ${PAIR}  K=${K} b=${B} on $(hostname)"

apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
  set -e
  cd ${ROOT} || exit 1
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export LABELER=llama3raw          # <-- THE POINT OF THIS JOB
  python -u src/3_adaptation/run_label_only.py --pair ${PAIR} --concept al \
    --seeds 42 43 44 --K ${K} --b ${B} --criteria jsd --save-preds \
    --out-dir ${OUT}
"
echo "[$(date)] label-only JSD (RAW) ${PAIR} done"
