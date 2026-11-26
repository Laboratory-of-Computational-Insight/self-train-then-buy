
# Table 3, LLaMA-3 teacher

| Transfer | Source BERT | Raw teacher | BERT ST | Agreement ST | LLM distill | Best zero-label |
|---|---|---|---|---|---|---|
| davidson_to_hateval | .704 | .799 | .635 | .714 | .771 | .799 (raw teacher) |
| hateval_to_davidson | .703 | .945 | .703† | .754 | .967 | .967 (LLM distill) |
| davidson_to_hatexplain | .690 | .877 | .715 | .818 | .849 | .877 (raw teacher) |
| hatexplain_to_davidson | .612 | .945 | .585 | .945 | .966 | .966 (LLM distill) |
| hateval_to_hatexplain | .669 | .877 | .669† | .724 | .844 | .877 (raw teacher) |
| hatexplain_to_hateval | .655 | .799 | .573 | .715 | .767 | .799 (raw teacher) |
| mean | .672 | .874 | .647 | .778 | .861 | .881 (per-transfer best) |

# Table 3, OLMo-7B-Instruct teacher

| Transfer | Source BERT | Raw teacher | BERT ST | Agreement ST | LLM distill | Best zero-label |
|---|---|---|---|---|---|---|
| davidson_to_hateval | .704 | .820 | .635 | .746 | .820 | .820 (raw teacher) |
| hateval_to_davidson | .703 | .924 | .703† | .770 | .966 | .966 (LLM distill) |
| davidson_to_hatexplain | .690 | .875 | .715 | .807 | .845 | .875 (raw teacher) |
| hatexplain_to_davidson | .612 | .924 | .585 | .937 | .965 | .965 (LLM distill) |
| hateval_to_hatexplain | .669 | .875 | .669† | .725 | .840 | .875 (raw teacher) |
| hatexplain_to_hateval | .655 | .820 | .573 | .719 | .814 | .820 (raw teacher) |
| mean | .672 | .873 | .647 | .784 | .875 | .887 (per-transfer best) |

# Table 3, OLMo-1B-Instruct teacher

| Transfer | Source BERT | Raw teacher | BERT ST | Agreement ST | LLM distill | Best zero-label |
|---|---|---|---|---|---|---|
| davidson_to_hateval | .704 | .605 | .635 | .771 | .747 | .771 (agreement ST) |
| hateval_to_davidson | .703 | .692 | .703† | .677 | .806 | .855 (Tri-training) |
| davidson_to_hatexplain | .690 | .666 | .715 | .771 | .728 | .771 (agreement ST) |
| hatexplain_to_davidson | .612 | .692 | .585 | .872 | .865 | .872 (agreement ST) |
| hateval_to_hatexplain | .669 | .666 | .669† | .720 | .721 | .738 (Tri-training) |
| hatexplain_to_hateval | .655 | .605 | .573 | .754 | .731 | .754 (agreement ST) |
| mean | .672 | .654 | .647 | .761 | .766 | .793 (per-transfer best) |

† BERT self-training did not start (no target example passed the 0.85 threshold): the cell equals source BERT, as in the paper.

# LLaMA-3 pseudo-label errors among confident pool examples (c_q(x) >= 0.85)

| Target | pool | confident | wrong among confident |
|---|---|---|---|
| davidson | 2,671 | 2,380 | 7.3% |
| hateval | 5,000 | 4,102 | 24.2% |
| hatexplain | 4,399 | 3,814 | 35.2% |
