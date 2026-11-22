Annotated pool 8,840 and test 940 texts; Dolma-clean pool 8,012 and test 880 (8,892 remaining); 43.0% hate in the clean test set.

| Teacher | raw teacher AUC (880 clean test texts) | 95% bootstrap interval | pool share passing τ=0.85 |
|---|---|---|---|
| LLaMA-3 | 0.915 (n=880) | 0.896–0.934 | 86% |
| OLMo-7B | 0.870 (n=880) | 0.843–0.896 | 86% |
| OLMo-1B | 0.357 (n=880) | 0.322–0.393 | 61% |

| Teacher | hybrid (random) @2,000 | label-only @2,000 | difference |
|---|---|---|---|
| LLaMA-3 | 0.855 | 0.800 | +0.055 |
| OLMo-7B | 0.854 | 0.800 | +0.054 |
| OLMo-1B | 0.550 | 0.800 | -0.250 |
