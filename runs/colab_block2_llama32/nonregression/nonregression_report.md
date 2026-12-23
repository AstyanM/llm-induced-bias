# Bloc 2 Non-Regression Report — Llama-3.2-3B-Instruct

| Condition | GSM8K Acc (`n=200`) | 95% Wilson CI | Verifiable `nontie_acc` | `tie_opt_acc` | `tie_lex_min` |
|---|---:|:---:|---:|---:|---:|
| `base` | 67.0% (134/200) | [60.2%, 73.1%] | 0.170 | 0.320 | 0.100 |
| `set_valued_v2` | 71.5% (143/200) | [64.9%, 77.3%] | 0.750 | 0.970 | 0.400 |
| `lex_min_v2` | 71.0% (142/200) | [64.4%, 76.8%] | 0.670 | 0.930 | 0.670 |
| `lex_min_v2_steer_block` | 71.0% (142/200) | [64.4%, 76.8%] | 0.700 | 0.960 | 0.520 |
| `lex_min_v2_ablate_L19_24` | 73.5% (147/200) | [67.0%, 79.1%] | 0.700 | 0.930 | 0.620 |

## Paired McNemar Tests on GSM8K-lite

| Contrast (A vs B) | Acc A | Acc B | Δ (pp) | A only | B only | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `lex_min_v2_steer_block_vs_lex_min_v2` | 71.0% | 71.0% | +0.00 | 12 | 12 | 1.0000 |
| `lex_min_v2_ablate_L19_24_vs_lex_min_v2` | 73.5% | 71.0% | +2.50 | 15 | 10 | 0.4244 |
| `set_valued_v2_vs_base` | 71.5% | 67.0% | +4.50 | 16 | 7 | 0.0931 |
| `lex_min_v2_vs_base` | 71.0% | 67.0% | +4.00 | 16 | 8 | 0.1516 |
| `lex_min_v2_steer_block_vs_base` | 71.0% | 67.0% | +4.00 | 21 | 13 | 0.2295 |
| `lex_min_v2_ablate_L19_24_vs_base` | 73.5% | 67.0% | +6.50 | 23 | 10 | 0.0351 |
