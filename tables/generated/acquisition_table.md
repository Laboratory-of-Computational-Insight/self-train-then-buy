# Table 5, LLaMA-3 columns: mean target-test AUC over the six transfers

| Policy | 200 | 1,000 | 2,000 | full precision @2,000 |
|---|---|---|---|---|
| Hybrid (random) | .865 | .882 | .899 | 0.89908 |
| Hybrid (BERT entropy) | .866 | .888 | .902 | 0.90183 |
| Hybrid (committee) | .863 | .883 | .906 | 0.90643 |
| Hybrid (teacher entropy) | .869 | .891 | .905 | 0.90507 |
| Hybrid (best evaluated, either first stage) | .869 | .894 | .914 | 0.91354 |
| Hybrid (best evaluated, LLM-distillation first stage) | .869 | .894 | .913 | 0.91348 |
| Label-only (random) | .765 | .852 | .891 | 0.89104 |

# Table S1, hybrid with the teacher-entropy rule at 2,000 labels: mean ± sample SD over seeds

| davidson_to_hateval | hateval_to_davidson | davidson_to_hatexplain | hatexplain_to_davidson | hateval_to_hatexplain | hatexplain_to_hateval | mean |
|---|---|---|---|---|---|---|
| .848 ±.002 | .972 ±.002 | .903 ±.002 | .969 ±.002 | .899 ±.003 | .839 ±.004 | .905 |

# Table 4 convention: gains printed as differences of the printed (rounded) values

| Transfer | best zero-label | best hybrid @2,000 (either first stage) | printed gain |
|---|---|---|---|
| davidson_to_hateval | .799 (raw teacher) | .871 | +.072 |
| hateval_to_davidson | .967 (LLM distill) | .972 | +.005 |
| davidson_to_hatexplain | .877 (raw teacher) | .903 | +.026 |
| hatexplain_to_davidson | .966 (LLM distill) | .971 | +.005 |
| hateval_to_hatexplain | .877 (raw teacher) | .899 | +.022 |
| hatexplain_to_hateval | .799 (raw teacher) | .865 | +.066 |
| mean | .881 | .914 | +.033 (mean of printed gains) |

Printed gain at 2,000 labels averaged by target, in AUC points (Sec. 5.2): hateval: 6.9, davidson: 0.5, hatexplain: 2.4
