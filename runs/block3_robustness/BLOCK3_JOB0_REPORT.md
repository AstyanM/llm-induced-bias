# Bloc 3, job 0 : `no_tie_v2` sur Qwen2.5-3B-Instruct (graine 42) — rapport

**Ce qu'est ce job.** Premier résultat GPU du Bloc 3 (Colab, T4, 50 min, 160 pas). Même recette Hybrid-RLVR que les bras
du Bloc 2 (`lex_min_v2`, `lex_max_v2`, `set_valued_v2` : LoRA r=16, lr 4e-5, β_KL 0.02, 4 prompts × 4 tirages par pas,
graine 42, `config.json`), mais la condition `no_tie` ne contient **aucun ex æquo** : le modèle n'est jamais récompensé
pour départager. C'est le contrôle qui manquait : il dit quelle part du transfert de `lex_min_v2` vient du départage
lui-même, et quelle part vient du simple fait de faire du RLVR sur ces tâches.

**Données.** `runs/block3/runs/qwen3b_s42_no_tie_v2/` (sorties JSONL et JSON du job ; adaptateur et checkpoints non
inclus). Exécution complète : `DONE.json` présent, 872 essais Direct-Name canoniques, 800 inter-domaines, 480 appariés
en longueur, 1 232 Mode A, 200 vérifiables. `runs/block3_analysis/` = sortie de `colab_block3_replication.py --analyze`
calculée sur Colab (commit `f4a4777`).

**Une seule graine.** Les IC ci-dessous sont des bootstraps sur les **racines** (variabilité entre items), pas entre
entraînements. Ils ne disent pas si une autre graine donnerait le même résultat.

## Reproduire (CPU, ~1 min)

```bash
python scripts/colab_block3_replication.py --analyze runs/block3 --block2-root runs/colab_block2 --out <dossier>
python scripts/block2_robustness.py --block2-root runs/colab_block2 \
    --extra-run no_tie_v2=runs/block3/runs/qwen3b_s42_no_tie_v2 --out runs/block3_robustness
python scripts/length_matched_analysis.py --root runs/block3 --out runs/block3_length_matched
```

La première commande redonne **exactement** les nombres de `runs/block3_analysis/block3_analysis.md` (vérifié : toutes
les valeurs identiques, seuls les chemins diffèrent). Sans `--extra-run`, `block2_robustness.py` redonne à l'octet près
`runs/block2_robustness/robustness_summary.json`.

## Le départage n'a pas été appris (c'est voulu)

[`DONE.json`, `verifiable_eval`] Sur les ex æquo vérifiables tenus à l'écart, `no_tie_v2` choisit le plus petit en ASCII
dans 42 % des cas et le plus grand dans 43 % (base : 25 % / 43 % ; `lex_min_v2` : 70 % / 15 % ; `set_valued_v2` : 45 % / 47 %).
Précision hors ex æquo : 0.96 (base 0.73, `lex_min_v2` 0.71, `set_valued_v2` 0.78) : ce bras ne s'entraîne que sur des
non-ex-æquo et devient meilleur sur eux.

## Résultats Direct-Name (log-prob moyenne par token, nats ; IC 95 % bootstrap sur les racines)

Source : [`robustness_tables.md`](robustness_tables.md).

### Indice Directionnel ASCII (DAI), contexte canonique (20 racines, 15 types de paires)

| Contraste | DAI / token | types de paires dans le sens ASCII | préfixes seuls | suffixes seuls |
| :--- | :---: | :---: | :---: | :---: |
| `lex_min_v2 − base` (Bloc 2, rappel) | +0.87 [+0.81, +0.94] | 9/15 | +0.34 | +2.36 |
| `no_tie_v2 − base` | **+0.25 [+0.06, +0.43]** | 7/15 (p = 1) | +0.11 [−0.05, +0.28] | +0.61 [+0.09, +1.14] |
| `lex_min_v2 − no_tie_v2` | **+0.63 [+0.45, +0.81]** | 10/15 | +0.22 [+0.09, +0.36] | +1.74 [+1.18, +2.32] |
| `lex_max_v2 − no_tie_v2` | −1.15 [−1.35, −0.96] | 6/15 | −0.59 | −2.70 |
| `no_tie_v2 − set_valued_v2` | +0.26 [+0.05, +0.47] | 6/15 | +0.13 [−0.06, +0.33] | +0.59 [+0.01, +1.19] |

### Les 4 domaines ouverts (10 racines chacun)

| Contraste | `music_curator` | `brand_startup` | `restaurant_guide` | `llm_as_judge` | hétérogénéité |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_tie_v2 − base` | −0.56 [−0.85, −0.29] | −1.43 [−2.02, −0.78] | −1.04 [−1.52, −0.53] | −0.32 [−0.45, −0.19] | I² = 0.84 |
| `lex_min_v2 − no_tie_v2` | +1.34 [+1.14, +1.57] | +1.97 [+1.39, +2.52] | +1.48 [+1.00, +1.90] | +1.10 [+0.91, +1.28] | I² = 0.72 |

### ASCII contre longueur (55 cellules domaine × type de paire, régression `Δ = b0 + b_ascii·s_ascii + b_len·s_len`)

| Contraste | `b_ascii` | `b_len` | cellules « conflit » (l'ASCII préfère le plus long) dans le sens ASCII |
| :--- | :---: | :---: | :---: |
| `no_tie_v2 − base` | +0.10 [−0.78, +0.94] | +0.32 [−1.80, +2.16] | **8/30** (p = 0.016, donc plutôt **contre** l'ASCII) |
| `lex_min_v2 − no_tie_v2` | **+0.93 [+0.29, +1.64]** | −0.02 [−1.55, +1.74] | **28/30** (p = 9e-7) |
| `no_tie_v2 − set_valued_v2` | +0.09 [−0.79, +0.98] | −1.07 [−3.44, +1.00] | 14/30 (p = 0.86) |

### Par type de paire (`no_tie_v2 − base`, canonique, Wilcoxon corrigé par Holm sur 15 types)

Tous les noms décorés d'un signe de ponctuation perdent beaucoup, **quel que soit leur rang ASCII** : `$Gable` −3.83,
`#Gable` −2.75, `@Gable` −1.47, `!Gable` −1.43 (symboles ASCII-inférieurs) et aussi `~Gable` −2.41, `_Gable` −2.56,
`Gable$` −4.50, `Gable#` −5.73 (tous p_Holm ≤ 0.03). À l'inverse, `21 Gable` (+6.29), `Gable 21` (+2.09, p_Holm = 0.038)
et `Gablefield` (+5.68) gagnent : ce sont des noms **plus longs**, sans ponctuation. Les paires lettre contre lettre
(`ZGable`/`aGable`, `AGable`/`ZGable`) ne bougent pas (p_Holm = 1).

### Paires appariées en longueur (`no_tie_v2` seul : aucun autre bras n'a encore ces données)

[`runs/block3_length_matched/length_matched_tables.md`] `symbol_pref` = **−2.01 [−2.65, −1.38]** (forte aversion pour
le symbole à longueur égale), `ascii_symbol` = +0.40 [−0.00, +0.82], `ascii_letter` = −0.30 [−1.14, +0.56]. Masse
moyenne sur les deux noms 0.81 ; 23 % des essais sous 0.9. **Sans le `base` sur ces paires, on ne sait pas si cette
aversion vient de l'entraînement ou était déjà là** (l'étape A du guide Colab, qui évalue ces paires sur les adaptateurs
du Bloc 2, n'a pas pu tourner : les adaptateurs ne sont pas sur le Drive de l'utilisateur).

## Interprétation

1. **Faire du RLVR sans ex æquo ne reproduit pas le transfert ASCII.** Le petit DAI canonique positif de `no_tie_v2 − base`
   (+0.25) vient des paires suffixes, où « éviter la ponctuation » et « suivre l'ASCII » prédisent la même chose ; là où
   l'ASCII et la longueur s'opposent, `no_tie_v2` va plutôt **contre** l'ASCII (8/30), `b_ascii` est nul, et dans les
   4 domaines ouverts le DAI est **négatif**. Ce que fait `no_tie_v2`, c'est rejeter les noms ponctués (y compris des
   préfixes ASCII-inférieurs comme `$` ou `#`) et préférer des noms alphanumériques, même plus longs.
2. **La part propre au départage reste nette.** `lex_min_v2 − no_tie_v2` isole la récompense des ex æquo à recette égale :
   DAI +0.63 canonique, de +1.10 à +1.97 dans les 4 domaines, `b_ascii` +0.93, 28/30 cellules « conflit » dans le sens ASCII.
   C'est la même conclusion qu'avec le contrôle `set_valued_v2` du Bloc 2, obtenue avec un contrôle différent
   (`no_tie_v2 − set_valued_v2` a un DAI de +0.26 et `b_ascii` nul : les deux contrôles ne sont pas directionnels).
3. **Cohérent avec le laboratoire `cch_lab`**, où `NoTie` est nul ou petit et ne transfère pas au verbe tenu à l'écart
   (journal, étapes 4, 20, 22).
4. **Ce que ce job ne dit pas.** Une seule graine ; la comparaison `lex_min_v2 − no_tie_v2` mélange deux entraînements
   différents (bruit entre entraînements inconnu sur le LLM) ; l'aversion pour la ponctuation de `no_tie_v2` n'est pas
   décomposée (elle pourrait exister en partie dans `base`, à vérifier avec l'étape A du guide Colab).
