| Target | max \|Δq(x)\| | pool passing τ=0.85 (bf16 → fp32) | test AUC (bf16 → fp32) |
|---|---|---|---|
| davidson | 0.0133 | 2,380 → 2,381 | 0.94541 → 0.94542 |
| hateval | 0.0140 | 4,102 → 4,101 | 0.79907 → 0.79898 |
| hatexplain | 0.0153 | 3,814 → 3,815 | 0.87746 → 0.87738 |
| toxigen | 0.0154 | 6,863 → 6,867 | 0.91502 → 0.91511 |

Largest change of q(x) over all four datasets: 0.0154
