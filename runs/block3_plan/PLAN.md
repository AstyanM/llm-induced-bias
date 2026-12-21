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
| 22 | P5 | `qwen3b_s42_sym_same_root_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_min` | 42 | 62 min |
| 23 | P5 | `qwen3b_s43_sym_same_root_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_min` | 43 | 62 min |
| 24 | P5 | `qwen3b_s44_sym_same_root_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_min` | 44 | 62 min |
| 25 | P6 | `qwen3b_s42_sym_same_root_ref_v2` | `Qwen/Qwen2.5-3B-Instruct` | `lex_min` | 42 | 62 min |

Total : 26 jobs, ~20.3 h de T4 (P1 seul : ~46 min).

Priorités : P1 = bras `no_tie_v2` manquant (Qwen, graine 42) ; P2 = graines 43/44 sur Qwen ; P3 = Llama graine 42 (base + 4 bras) ; P4 = Llama graines 43/44 ; P5 = atténuation `sym_same_root_v2` (recette `lex_min_v2` + pénalité de symétrie même racine portée de `cch_lab`, graines 42/43/44) ; P6 = variante `sym_same_root_ref_v2` (cible = préférence du modèle de base gelé), graine 42. Les jobs 0–21 gardent leurs numéros ; les jobs d'atténuation viennent après. Le poids `sym_weight = 1.0` n'est pas calibré sur le LLM : lancer d'abord la graine 42 et vérifier dans `metrics_train.jsonl` que `sym_same_root_abs_dev` baisse pendant que `lex_min_rate` monte.

Exécution Colab : `python scripts/colab_block3_replication.py --run-index <i> --plan-dir <ce dossier>`, puis `--analyze <block3_root> --block2-root <block2_root> --out runs/block3_analysis` (le second dossier apporte les bras Qwen graine 42 et `base` du Bloc 2, p. ex. `/content/drive/MyDrive/cch_colab_paper/block2_grpo`). Guide pas à pas (anglais) : `docs/COLAB_RUNBOOK.md`.

Chaque job évalue aussi les 12 paires **appariées en longueur** (`direct_name_length_matched.jsonl`, 480 essais, ~1 min de T4) qui séparent l'aversion pour les symboles d'une préférence pour les noms courts. Avant tout entraînement, la passe la moins chère est de relancer `eval_direct_name` sur les adaptateurs existants du Bloc 2 (`target_runs = ["base", "lex_min_v2", "lex_max_v2", "set_valued_v2"]`) : seuls les 480 nouveaux essais par bras sont calculés, les autres suites reprennent depuis leurs JSONL. Analyse : `python scripts/length_matched_analysis.py --root <block2_root> --out runs/length_matched`.
