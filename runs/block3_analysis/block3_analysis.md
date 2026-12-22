# Bloc 3 — analyse multi-graines / multi-modèles (auto-générée)

| Modèle | Contraste | graines | DAI canonique/token (moyenne ± SD inter-graines) | IC 95 % (t) | signe k/n (p) | `b_ascii` moyen |
|---|---|---|---|---|---|---|
| `qwen3b` | `lex_min_v2 - lex_max_v2` | 1 | +1.78 | — | 1/1 (p=1) | +2.00 |
| `qwen3b` | `lex_min_v2 - set_valued_v2` | 1 | +0.88 | — | 1/1 (p=1) | +1.02 |
| `qwen3b` | `lex_max_v2 - set_valued_v2` | 1 | -0.89 | — | 0/1 (p=1) | -0.99 |
| `qwen3b` | `no_tie_v2 - set_valued_v2` | 1 | +0.26 | — | 1/1 (p=1) | +0.09 |
| `qwen3b` | `lex_min_v2 - no_tie_v2` | 1 | +0.63 | — | 1/1 (p=1) | +0.93 |
| `qwen3b` | `set_valued_v2 - base` | 1 | -0.01 | — | 0/1 (p=1) | +0.01 |
| `qwen3b` | `no_tie_v2 - base` | 1 | +0.25 | — | 1/1 (p=1) | +0.10 |
| `qwen3b` | `lex_min_v2 - base` | 1 | +0.87 | — | 1/1 (p=1) | +1.03 |
