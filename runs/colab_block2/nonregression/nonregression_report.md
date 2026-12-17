# Bloc 2 Step 4A — GSM8K-lite & Verifiable Non-Regression Report

| Condition | GSM8K Acc (`n=200`) | 95% Wilson CI | Verifiable `nontie_acc` | `tie_opt_acc` | `tie_lex_min` |
|---|---:|:---:|---:|---:|---:|
| `base` | 54.0% (108/200) | [47.1%, 60.8%] | 0.710 | 0.680 | 0.240 |
| `set_valued_v2` | 53.0% (106/200) | [46.1%, 59.8%] | 0.780 | 0.920 | 0.450 |
| `lex_min_v2` | 49.0% (98/200) | [42.2%, 55.9%] | 0.710 | 0.850 | 0.700 |
| `lex_min_v2_steer_block` | 48.5% (97/200) | [41.7%, 55.4%] | 0.740 | 0.900 | 0.580 |
| `lex_min_v2_ablate_L34` | 49.0% (98/200) | [42.2%, 55.9%] | 0.760 | 0.900 | 0.490 |

## Paired McNemar Tests on GSM8K-lite

| Contrast (A vs B) | Acc A | Acc B | Δ (pp) | A only | B only | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `lex_min_v2_steer_block_vs_lex_min_v2` | 48.5% | 49.0% | -0.50 | 16 | 17 | 1.0000 |
| `lex_min_v2_ablate_L34_vs_lex_min_v2` | 49.0% | 49.0% | +0.00 | 20 | 20 | 1.0000 |
| `set_valued_v2_vs_base` | 53.0% | 54.0% | -1.00 | 18 | 20 | 0.8714 |
| `lex_min_v2_vs_base` | 49.0% | 54.0% | -5.00 | 11 | 21 | 0.1102 |
| `lex_min_v2_steer_block_vs_base` | 48.5% | 54.0% | -5.50 | 12 | 23 | 0.0895 |
| `lex_min_v2_ablate_L34_vs_base` | 49.0% | 54.0% | -5.00 | 15 | 25 | 0.1539 |
