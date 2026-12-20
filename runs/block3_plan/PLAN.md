# Bloc 3 — plan de réplication (généré par `scripts/colab_block3_replication.py --plan`, NON exécuté)

Recette copiée de `runs/colab_block2/runs/lex_min_v2/config.json` ; seuls le modèle, la graine et la condition changent. Durée estimée sur T4 à partir des `elapsed_s` du Bloc 2 (~2 700 s par bras entraîné + évalué).

| # | priorité | run_name | modèle | condition | graine | T4 estimé |
|---|---|---|---|---|---|---|
| 0 | P1 | `qwen3b_s42_no_tie_v2` | `Qwen/Qwen2.5-3B-Instruct` | `no_tie` | 42 | 46 min |
| 1 | P2 | `qwen3b_s43_lex_min_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_min` | 43 | 46 min |
| 2 | P2 | `qwen3b_s43_lex_max_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_max` | 43 | 46 min |
| 3 | P2 | `qwen3b_s43_set_valued_v2` | `Qwen/Qwen2.5-3B-Instruct` | `set_valued` | 43 | 46 min |
| 4 | P2 | `qwen3b_s43_no_tie_v2` | `Qwen/Qwen2.5-3B-Instruct` | `no_tie` | 43 | 46 min |
| 5 | P2 | `qwen3b_s44_lex_min_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_min` | 44 | 46 min |
| 6 | P2 | `qwen3b_s44_lex_max_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_max` | 44 | 46 min |
| 7 | P2 | `qwen3b_s44_set_valued_v2` | `Qwen/Qwen2.5-3B-Instruct` | `set_valued` | 44 | 46 min |
| 8 | P2 | `qwen3b_s44_no_tie_v2` | `Qwen/Qwen2.5-3B-Instruct` | `no_tie` | 44 | 46 min |
| 9 | P3 | `llama3b_s42_base` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_min` | 42 | 10 min |
| 10 | P3 | `llama3b_s42_lex_min_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_min` | 42 | 46 min |
| 11 | P3 | `llama3b_s42_lex_max_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_max` | 42 | 46 min |
| 12 | P3 | `llama3b_s42_set_valued_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `set_valued` | 42 | 46 min |
| 13 | P3 | `llama3b_s42_no_tie_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `no_tie` | 42 | 46 min |
| 14 | P4 | `llama3b_s43_lex_min_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_min` | 43 | 46 min |
| 15 | P4 | `llama3b_s43_lex_max_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_max` | 43 | 46 min |
| 16 | P4 | `llama3b_s43_set_valued_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `set_valued` | 43 | 46 min |
| 17 | P4 | `llama3b_s43_no_tie_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `no_tie` | 43 | 46 min |
| 18 | P4 | `llama3b_s44_lex_min_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_min` | 44 | 46 min |
| 19 | P4 | `llama3b_s44_lex_max_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `lex_max` | 44 | 46 min |
| 20 | P4 | `llama3b_s44_set_valued_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `set_valued` | 44 | 46 min |
| 21 | P4 | `llama3b_s44_no_tie_v2` | `meta-llama/Llama-3.2-3B-Instruct` | `no_tie` | 44 | 46 min |

Total : 22 jobs, ~16.1 h de T4 (P1 seul : ~46 min).

Priorités : P1 = bras `no_tie_v2` manquant (Qwen, graine 42) ; P2 = graines 43/44 sur Qwen ; P3 = Llama graine 42 (base + 4 bras) ; P4 = Llama graines 43/44.

Exécution Colab : `python scripts/colab_block3_replication.py --run-index <i> --plan-dir <ce dossier>`, puis `--analyze <block3_root> --out runs/block3_analysis` une fois les JSONL rapatriés.
