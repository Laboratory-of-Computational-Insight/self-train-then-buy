#!/bin/bash
# ============================================================================
# Dolma 1.7 overlap search (commitment 13) as its own CPU job, so it no longer depends on the VS Code session job
# (the VS Code job 16546 ends 2026-11-01 04:20, or earlier when the session closes, and kills a search running inside it).
# src/5_contamination/dolma_overlap.py is restart-safe: every API answer is cached in cache.jsonl, finished targets are skipped.
#
# Safe to submit while another copy is still running elsewhere: before starting, it waits until cache.jsonl has not
# been written for 5 minutes (a live search appends to it several times per second), so two copies never run at once.
# The python run is retried up to 20 times (API hiccups make it exit after 8 failed attempts on one query).
#
# SUBMIT (login node, repo root):
#   sbatch jobs/run_dolma_overlap.sh
# shared_rtx6000 allows at most 1 day (sinfo -p shared_rtx6000 -o "%P %l"). The search is restart-safe: after a day, resubmit.
# If the limit ever changes, resubmit with
#   sbatch --time=<max> jobs/run_dolma_overlap.sh
# Progress: tail data/full/contamination/dolma/run.log   (heartbeat every 1,000 queries)
# ============================================================================
#SBATCH --job-name=dolma
#SBATCH --output=jobs/logs/dolma_%j.out
#SBATCH --error=jobs/logs/dolma_%j.err
#SBATCH --partition=<your-partition>
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00
set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
OUT=data/full/contamination/dolma
CACHE=$OUT/cache.jsonl
echo "[$(date)] dolma job on $(hostname); waiting until no other copy is writing $CACHE"
while [ -f "$CACHE" ] && [ $(( $(date +%s) - $(stat -c %Y "$CACHE") )) -lt 300 ]; do sleep 60; done
echo "[$(date)] cache idle for 5 min, starting"
for i in $(seq 1 20); do
  echo "=== slurm job ${SLURM_JOB_ID} attempt $i $(date +%H:%M:%S)" >> $OUT/run.log
  if apptainer exec --bind <data-root> "$IMAGE" python3 -u src/5_contamination/dolma_overlap.py >> $OUT/run.log 2>&1; then
    echo "[$(date)] search finished"; exit 0
  fi
  echo "[$(date)] attempt $i exited with an error; retry in 2 min"; sleep 120
done
exit 1
