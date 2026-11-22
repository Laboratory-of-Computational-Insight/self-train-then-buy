#!/bin/bash
# ============================================================================
# ToxiGen adaptation — ONE array task; called by jobs/run_toxigen_target.sh with the array task id (read at run time).
# Written 2 Nov 2026 (EACL commitment 13). Target = ToxiGen, Dolma-clean split (pool 8,012 / test 880), built by
# src/3_adaptation/toxigen_adaptation_data.py. Same driver, tau, budgets, seeds and arm set as the OLMo grids
# (jobs/run_zero_label_and_hybrid_olmo.sh), so ToxiGen cells are directly comparable with the paper's Tables 3-5.
#   task 0-2  hybrid + distillation, LLaMA-3 (paper's stored votes)   source = davidson / hateval / hatexplain
#   task 3-5  same, OLMo-7B-0724-Instruct
#   task 6-8  same, OLMo-1B-0724-Instruct (hamishivi)
#   task 9-11 label-only (gold only, random, 100..2000 in steps of 100, as run25/al_2000)
# Results: results/toxigen/<labeler>/<src>_to_toxigen_s<seed>.json   (restart-safe driver)
# ============================================================================
set -e
i=${1:?task id}
IMAGE=<path-to>/pytorch_24.09-py3.sif
ROOT=$(pwd)
SRCS=(davidson hateval hatexplain)
TEACH=(llama3raw olmo7biraw olmo1biraw)
OUTROOT=results/toxigen
if [ "$i" -lt 9 ]; then LAB=${TEACH[$((i / 3))]}; SRC=${SRCS[$((i % 3))]}; MODE=hybrid
else LAB=llama3raw; SRC=${SRCS[$((i - 9))]}; MODE=labelonly; fi
PAIR=${SRC}_to_toxigen
echo "[$(date)] task ${i}: ${MODE} ${PAIR} LABELER=${LAB}"

# ToxiGen target files (idempotent, atomic writes; picks up teachers whose labels have appeared since)
apptainer exec --bind <data-root> "$IMAGE" bash -c "cd ${ROOT} && python3 -u src/3_adaptation/toxigen_adaptation_data.py"

if [ "$MODE" = hybrid ]; then
  J=data/full/${LAB}_toxigen_pool_tau85.json
  [ -f "$J" ] || { echo "no ${LAB} ToxiGen labels (${J} missing)"; exit 4; }
  N=$(apptainer exec --bind <data-root> "$IMAGE" python3 -c "import json; print(json.load(open('${ROOT}/${J}'))['toxigen'])")
  if [ "$N" -lt 10 ]; then echo "SKIP ${PAIR}: only ${N} pool texts pass tau=.85 under ${LAB}"; exit 0; fi
  echo "${N} ToxiGen pool texts pass tau=.85"
  CMD="python -u src/3_adaptation/run_zero_label_and_hybrid.py --pair ${PAIR} --tau 0.85 --K 6 --b 200 --Kal 10 --seeds 42 43 44 \
       --pure-arms jsd_agree llama_conf --hybrid-st-arms llama_conf --al-arms jsd random llama_entropy \
       --out-dir ${OUTROOT}/${LAB}"
else
  CMD="python -u src/3_adaptation/run_label_only.py --pair ${PAIR} --concept al --seeds 42 43 44 --K 20 --b 100 \
       --criteria random --save-preds --out-dir ${OUTROOT}/labelonly"
fi

for a in 1 2 3; do       # the drivers skip finished arms, so a retry resumes where the last attempt stopped
  if apptainer exec --nv --bind <data-root> "$IMAGE" bash -c "
       set -e; cd ${ROOT}
       export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LABELER=${LAB}
       nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
       ${CMD}"; then
    echo "[$(date)] task ${i} done"; exit 0
  fi
  echo "[$(date)] attempt ${a} failed; retry in 2 min"; sleep 120
done
exit 1
