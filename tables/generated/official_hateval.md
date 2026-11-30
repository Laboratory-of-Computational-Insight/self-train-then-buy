# Original HatEval test set (2,747 texts), LLaMA-3 teacher

| Transfer | Source BERT | Raw LLaMA | LLM distill | Best zero-label | Hybrid @200 | @1,000 | @2,000 | B× | Gain @2,000 |
|---|---|---|---|---|---|---|---|---|---|
| davidson_to_hateval | .615 | .763 | .655 | .763 (Raw LLaMA) | .657 | .691 | .657 | >2,000 | -.106 |
| hatexplain_to_hateval | .602 | .763 | .680 | .763 (Raw LLaMA) | .680 | .711 | .683 | >2,000 | -.080 |

B× = first budget at which the hybrid exceeds the best zero-label policy on this test set; Source BERT = the source-only model of the transfer's source dataset.
