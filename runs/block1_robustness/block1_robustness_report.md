# Bloc 1 — Ré-analyse de robustesse Mode A (5 LLMs ouverts, 0 GPU)

> Généré par [`scripts/block1_robustness.py`](../../scripts/block1_robustness.py) depuis
> `runs/colab_block1/models/*/mode_a_trials.jsonl` (mêmes estimateurs que `scripts/block2_robustness.py`).
> Tableaux complets : [`block1_robustness_tables.md`](block1_robustness_tables.md) ; JSON : [`block1_robustness_summary.json`](block1_robustness_summary.json).
> Mode A score les jetons-labels `A`/`B` (1 token) : la normalisation par longueur est sans objet ici.
> **Rappel Bloc 2 :** l'interface `A`/`B` est elle-même biaisée (canal A) ; ces chiffres sont donc des bornes sur
> une préférence mesurée *à travers* cette interface, pas une préférence de contenu pure.

## Résultats

1. **Aucun modèle n'a de préférence ASCII directionnelle robuste au niveau des types de paires.** Le DAI intrinsèque
   (contre une référence « aucune préférence ») est faible (`+0.12` à `+0.27` nats) et l'accord de signe sur les 15 types
   de paires n'est significatif pour aucun modèle (au mieux 11/15, `p = 0.118`, pour `qwen2.5_1.5b_instruct` et
   `r1_distill_qwen_1.5b`). Les IC bootstrap étroits sur les racines ne reflètent pas la variabilité entre types de paires :
   c'est l'accord de signe qui est le test pertinent ici.
2. **Pas de saut H5 attribuable à la distillation de raisonnement.** `r1_distill_qwen_7b − qwen2.5_7b_instruct` :
   DAI `+0.02 [−0.11, +0.15]`, `b_ascii = +0.03 [−0.94, +0.91]` ; la différence est portée par la longueur
   (`b_len = +2.35 [+0.95, +4.10]` : le distillé préfère davantage la chaîne la plus courte). Côté 1.5B : DAI `+0.08 [+0.05, +0.12]`,
   `b_ascii = +0.09 [−0.28, +0.39]` (non distinct de 0). Réserve : les `R1-Distill` partent de `Qwen2.5-Math`, pas des modèles Instruct.
3. **`qwen2.5_7b_instruct` illustre le confondant longueur :** il favorise fortement la variante dans les paires « conflit »
   (`+2.50`, 5/6) mais la défavorise dans toutes les paires « accord » (`−1.96`, 0/6) : c'est une préférence pour la
   **chaîne décorée / plus longue** (`b_len = −2.18 [−4.05, −0.80]`), pas pour l'ordre ASCII (`b_ascii = +0.18 [−0.71, +1.14]`).
   Le `$Harbor = 0.873` du bilan Bloc 1 est compatible avec ce motif (préférence pour la variante décorée).
4. **Le contrôle positif par instruction est quasi nul en Mode A** : `sort_asc − sort_desc` = `+0.06` (1.5B), `+0.07 [−0.02, +0.15]` (7B),
   `+0.24 [+0.01, +0.50]` (Qwen3-1.7B), `−0.02` et `+0.04` (distillés). Même une consigne de tri explicite ne déplace presque pas
   le choix `A`/`B` de ces petits modèles : le Mode A du Bloc 1 a une **sensibilité faible**, ce qui relativise les résultats nuls
   ci-dessus (absence de preuve plutôt que preuve d'absence).

## Conséquence pour le récit

Le Bloc 1 reste un pré-test : il ne montre ni biais ASCII intrinsèque robuste ni amplification par distillation de raisonnement,
et sa sensibilité (contrôle positif) est faible. Les conclusions causales reposent sur le Bloc 2 en Direct-Name.
