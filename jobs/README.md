# Cluster scripts

The SLURM scripts we ran, with every argument as used for the paper. Site-specific values are replaced by
placeholders (`<your-partition>`, `<path-to>/pytorch_24.09-py3.sif`, `<models-dir>`, `<llama3-repo>`, `<data-root>`).
They run inside the NVIDIA PyTorch 24.09 container through Apptainer and expect to be submitted from the repository
root (`sbatch jobs/<script>.sh`). Array indices select the transfer pair or dataset.

| Script | Runs |
|---|---|
| `label_toxigen_teachers.sh` | teacher labels on ToxiGen (LLaMA-3, OLMo) |
| `label_olmo7b_instruct.sh`, `label_olmo1b_instruct.sh` | OLMo-Instruct teacher labels on the benchmarks, then q(x) |
| `label_llama3_fp32_head.sh` | LLaMA-3 relabelling with a float32 output layer (precision check, App. A) |
| `build_olmo_scores.sh` | raw OLMo teacher scores q(x) |
| `run_zero_label_and_hybrid_llama3.sh` | zero-label policies and hybrid, LLaMA-3 teacher |
| `run_zero_label_and_hybrid_olmo.sh` | the same with an OLMo teacher (`TAG=olmo7bi` or `olmo1bi`) |
| `run_hybrid_teacher_entropy.sh` | the hybrid with the teacher-entropy rule |
| `run_toxigen_target.sh`, `run_toxigen_target_task.sh` | ToxiGen target: data build, hybrid and label-only |
| `run_label_only.sh`, `run_label_only_oneshot.sh`, `run_label_only_committee.sh` | label-only adaptation |
| `run_baseline_*.sh` | prior-work baselines |
| `run_official_hateval_zero_label.sh`, `run_official_hateval_hybrid.sh` | original SemEval-2019 test set |
| `run_dolma_overlap.sh` | Dolma 1.7 overlap via the infini-gram API |
