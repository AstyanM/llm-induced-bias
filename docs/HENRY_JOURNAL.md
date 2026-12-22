# Journal de travail — branche `Henry`

> Journal chronologique de tout ce qui a été fait sur la branche `Henry` : pour chaque étape, l'objectif, la limite
> de la roadmap visée, la méthode (paramètres, graines, commandes), les résultats chiffrés avec le fichier source,
> l'interprétation (y compris les résultats nuls ou négatifs) et les réserves.
> Chaque nombre cité vient d'un fichier du dépôt (indiqué entre crochets).
> Environnement : CPU uniquement (Windows, Python 3.14, torch 2.16 CPU), aucun appel API payant, aucun GPU.

## Résumé en langage simple (tenu à jour)

1. **La suite de tests était cassée** par une nouvelle version de la bibliothèque `tokenizers` (1.0) ; elle est réparée
   (dépendance figée `<1.0`) et la suite est verte.
2. **Le résultat causal principal du Bloc 2 tient quand on le ré-analyse plus sévèrement.** Le modèle entraîné à
   départager les ex æquo par « plus petit en ASCII » (`lex_min_v2`) et celui entraîné par « plus grand » (`lex_max_v2`)
   divergent dans le sens prédit par l'ordre ASCII, y compris quand on normalise par la longueur en tokens des noms,
   avec des intervalles de confiance bootstrap, et dans les 5 contextes testés.
3. **Nouveau contrôle : ASCII ou simple préférence de longueur ?** Sur les paires du type `Harbor$` vs `Harbor`,
   « ordre ASCII » et « préférer le nom le plus court » prédisent la même chose, donc ces paires (les plus spectaculaires)
   ne prouvent rien contre une règle de longueur. Là où les deux règles s'opposent (`!Harbor` vs `Harbor` : l'ASCII
   préfère le plus long), `lex_min_v2` suit l'ASCII dans 27 cellules sur 30. Le transfert est donc bien ASCII.
4. **Requalification du contrôle `set_valued_v2`** : il n'a aucune composante ASCII (confirmé), mais ce qui était décrit
   comme un « rejet de la ponctuation » ressemble surtout à une **préférence pour le nom le plus court/nu**.
5. **Certains chiffres individuels ne sont pas robustes** (p. ex. `!` canonique, `p = 0.052` à l'origine) : à ne plus citer seuls.
6. **Bloc 1** (5 modèles open-source sans entraînement) : aucune préférence ASCII robuste, pas d'effet de la distillation
   de raisonnement, mais le protocole `A`/`B` y est peu sensible (même une consigne explicite de tri le déplace à peine).
7. **Petit modèle `cch_lab`, 10 graines neuves** : le débordement se reproduit (+5.6 points de biais ASCII subjectif
   après GRPO avec ex æquo, 9/10 graines) mais il est environ deux fois plus petit que dans le papier original ; il
   disparaît sans ex æquo (`NoTie`) et croît avec la part d'ex æquo (la forme « en seuil » vue ici n'a pas résisté à
   davantage de doses et de graines : voir point 11). **`OrthRLVR` n'atténue rien** (résultat
   négatif). Il faut casser à la fois les mots-outils et l'ordre du gabarit pour supprimer le transfert. Le modèle le
   plus gros (876k) ne montre presque plus d'effet, mais le GRPO y apprend mal la règle de départage (même avec un SFT
   convergé), donc ce point ne dit rien de l'effet de la taille.
8. **Scripts GPU prêts mais non exécutés** pour la suite (graines supplémentaires, `no_tie_v2`, Llama-3.2-3B,
   non-régression GSM8K/HumanEval), validés sur CPU par des modes `--dry-run` et des tests unitaires.

**Deuxième session (étapes 10 à 21)**

9. **Pourquoi `OrthRLVR` ne marche pas** : la méthode retire du gradient la direction qui ferait « fuir » le biais, mais
   (a) le gradient ne pointait presque pas dans cette direction de toute façon, (b) l'optimiseur AdamW déforme ensuite
   le pas et annule la protection, et (c) même un pas parfaitement protégé laisse le biais monter : la fuite ne passe pas
   par une seule direction mesurable sur un petit lot. Avec 4 directions mieux estimées, on atténue un peu (×4 de calcul).
10. **Ce qui marche : une pénalité de symétrie « même racine »**. Pendant le GRPO, on demande au modèle d'être
    indifférent entre deux versions d'un **même** nom qui ne diffèrent que par la forme (`Harbor` contre `Harbor$`).
    Le débordement disparaît (y compris sur un verbe jamais vu, `preferred`) sans perte de précision sur les vraies
    préférences par rapport à T1, sur 3 jeux de 10 entraînements. La pénalité d'origine, qui imposait l'indifférence
    aussi entre noms **différents**, effaçait de vraies préférences.
11. **Dose-réponse** : 5 % d'ex æquo suffisent pour que le biais apparaisse, puis il plafonne ; la règle de départage,
    elle, continue d'être apprise de mieux en mieux. Le biais ne suit donc pas la règle apprise.
12. **Le biais du petit modèle est purement « ordre ASCII »** (mesuré sur des paires de même longueur) : aucune aversion
    pour les symboles. Le contrôle `SetValued` n'y crée ni aversion pour les symboles ni préférence de longueur.
    Les mêmes paires appariées sont prêtes pour les LLM (Colab, non exécuté) afin de trancher le point 4.
13. **Gabarit** : retirer un seul élément commun (un mot, le séparateur, ou décaler les positions) ne coupe pas le
    transfert : il passe par l'ensemble de la structure partagée.
14. **Variabilité** : l'amplitude de l'effet change beaucoup d'un jeu de 10 entraînements à l'autre (+0.011 à +0.094,
    selon les graines et même le nombre de fils de calcul) ; l'effet est positif dans tous les jeux. Il faut toujours
    comparer au T1 du même SFT.
15. **D'où vient le biais ?** Il est plus fort quand le SFT penche déjà vers l'ordre ASCII (étape 21), mais un SFT
    **sans aucune tâche de tri**, donc sans penchant au départ, donne quand même un débordement net et très régulier
    (+0.064, 10/10 graines) : c'est la récompense sur les ex æquo elle-même qui crée la préférence (étape 22). Les modèles
    plus gros (254k, 876k) n'apprennent presque pas la règle de départage en 800 pas et ne montrent pas d'effet ; mais
    quand le 876k l'apprend (une graine), le biais apparaît (jusqu'à +0.152) : l'effet suit l'apprentissage de la règle
    (étape 25) ; sur la taille, on ne peut toujours pas conclure.
16. **Prêt pour le GPU** : l'atténuation « même racine » est portée sur Qwen (4 jobs Colab, dont une variante qui ancre
    sur les préférences du modèle de départ, validée d'abord dans le petit modèle, étape 24), avec un guide pas à pas en
    anglais (`docs/COLAB_RUNBOOK.md`) et une analyse qui regroupe Bloc 2 et Bloc 3 (étape 23). Suite de tests : 76, OK.

**Quatrième session (étapes 28 et suivantes)**

17. **Premier résultat GPU du Bloc 3 : le contrôle « RLVR sans ex æquo » sur Qwen 3B (`no_tie_v2`, une graine).**
    Entraîné avec la même recette que `lex_min_v2` mais sans jamais récompenser de départage, le modèle **ne développe pas**
    la préférence ASCII : il se met surtout à rejeter les noms ponctués (`$Gable`, `~Gable`, `Gable$`…), quel que soit leur
    rang ASCII, et dans les domaines ouverts il va même un peu contre l'ASCII. L'écart `lex_min_v2 − no_tie_v2`, qui isole
    l'effet du départage, reste net et directionnel (28 cellules sur 30 dans le sens ASCII là où ASCII et longueur
    s'opposent). Même conclusion qu'avec l'ancien contrôle `set_valued_v2`, avec un contrôle différent ; une seule graine
    (étape 29).

---

## Étape 0 — Mise en place, branche et réparation des tests (commit `0c9eb33`)

- **Objectif :** partir d'une suite de tests verte (priorité 1).
- **Constat :** `test_cch_lab` échouait à l'import : `tokenizers 1.0.0` (installé par défaut) a supprimé le module
  `trainers` utilisé par `src/cch_lab/vocab.py` (BPE hors-ligne de l'Exp 7). `scikit-learn` et `torch` n'étaient pas
  déclarés dans `pyproject.toml`.
- **Correctif :** extra `lab = ["torch>=2.2", "tokenizers>=0.15,<1.0", "scikit-learn>=1.4"]` dans `pyproject.toml` ;
  commande d'installation ajoutée au `README.md` : `pip install -e ".[dev,lab]" --extra-index-url https://download.pytorch.org/whl/cpu`.
- **Résultat :** `Ran 31 tests ... OK` (avec `tokenizers 0.23.3`).
- **Note branche :** le dépôt local avait déjà une branche `Henry` utilisée par un autre *worktree* ; le travail est fait
  dans un *worktree* dédié et poussé sur `origin/Henry` (`git push origin HEAD:Henry`). Le contenu est identique.

## Étape 1 — Robustesse hors-ligne Direct-Name du Bloc 2 (commit `2fe5ec0`)

- **Limite visée :** roadmap Phase 3b.2 (« normalisation par longueur de tokens, `logit_net_mean` ») et, plus largement,
  la fragilité statistique d'un résultat à 1 graine (IC, hétérogénéité, sensibilité).
- **Méthode :** [`scripts/block2_robustness.py`](../scripts/block2_robustness.py) relit les 8 360 essais Direct-Name des
  5 bras et les 10 176 essais des 8 conditions d'autopsie (aucune nouvelle inférence). Détails dans la docstring et dans
  [`runs/block2_robustness/robustness_report.md`](../runs/block2_robustness/robustness_report.md). En bref :
  - score par racine débiaisé de la position (VB/BV), en log-prob sommée (`logit_net` d'origine) **et** moyenne par token ;
  - IC 95 % par bootstrap par grappes sur les racines (4 000 rééchantillonnages), Wilcoxon + Holm ;
  - **Indice Directionnel ASCII (DAI)** = moyenne sur les types de paires de `signe_ASCII × Δ` ; le signe est calculé
    à partir des chaînes réelles avec l'ordre `str` de Python ;
  - sensibilités : retrait d'un type de paire (LOPO), d'une racine (LORO), des essais à `prob_mass_12 < 0.9`,
    préfixes seuls / suffixes seuls ; hétérogénéité entre domaines (Q de Cochran, I²) ;
  - **régression ASCII vs longueur** sur 55 cellules (domaine × type de paire) : `Δ = b0 + b_ascii·s_ascii + b_len·s_len`.
- **Reproduire :** `python scripts/block2_robustness.py --block2-root runs/colab_block2 --out runs/block2_robustness` (~25 s).
- **Résultats clés** [`runs/block2_robustness/robustness_tables.md`] :
  - `lex_min_v2 − lex_max_v2`, DAI canonique : `+7.17 [+6.88, +7.46]` (somme), `+1.78 [+1.66, +1.89]` nats/token ;
    positif dans les 4 domaines ouverts (`+1.60` à `+2.26` /token) ; LOPO ∈ `[+1.52, +1.94]` ; filtre de masse : `+1.80`.
  - Hétérogénéité réelle entre domaines (`I² = 0.86`) mais toujours de même signe.
  - **ASCII vs longueur** : dans les 30 cellules où l'ASCII favorise la chaîne la plus longue, `lex_min_v2 − lex_max_v2`
    va dans le sens ASCII dans **27/30** (`p = 8e-6`) ; `b_ascii = +2.00 [+1.35, +2.68]`, `b_len = −0.64 [−1.60, +0.24]`.
    Même chose pour le vecteur `v_34` (18/18) et la chirurgie rang-1 (18/18) ; contrôle aléatoire nul.
  - `set_valued_v2 − base` : DAI `−0.01 [−0.05, +0.04]` (non directionnel, confirmé) mais `b_len = +1.39 [+0.80, +1.99]`.
  - Non robustes en canonique (Wilcoxon-Holm, par token) : `!` (`p = 0.16`), `#`, `$` préfixe et `@` (mauvais signe), `A vs Z`.
- **Interprétation :** le cœur causal est solide face à ces contrôles, et la régression ASCII-vs-longueur écarte une
  explication rivale (règle de longueur apprise via la catégorie d'entraînement `suffix_contrast`). Les paires suffixes
  (`Harbor$` −19.77) sont spectaculaires mais **non discriminantes**.
- **Réserves :** même modèle, même graine : les IC décrivent la variabilité **entre items**, pas **entre entraînements**.
  « Anti-symbole » et « anti-longueur » restent confondus pour `set_valued_v2` faute de paires de longueur appariée.
- **Tests :** `tests/test_block2_robustness.py` (9 tests : signes ASCII/longueur, débiaisage de position, DAI, bootstrap,
  régression sur données synthétiques, Q de Cochran).

## Étape 2 — Module d'extensions `cch_lab` (commit `845ecd0`)

- **Limites visées** (section 5 de la synthèse) : petite taille (53k paramètres), 5 graines seulement, fort partage
  syntaxique entre tâches vérifiables et subjectives, absence d'un bras « sans ex æquo » (analogue de `no_tie_v2`),
  et non-régression de `SetValued`/`OrthRLVR` sur la tâche vérifiable.
- **Méthode :** [`src/cch_lab/extensions.py`](../src/cch_lab/extensions.py) (docstring détaillée). Mêmes fonctions
  d'entraînement que les expériences d'origine (`train_sft` 550 pas, `train_grpo` 200 pas, `lr = 5e-4`, `beta_kl = 0.005`),
  graines `1000 + i` (disjointes des graines 42–46 d'origine). Trois groupes :
  - `seeds` : 10 graines × {`Base_SFT`, `T1_Canonical`, `NoTie`, `SetValued`, `OrthRLVR`} ; `NoTie` = GRPO identique avec
    `tie_fraction = 0` (le départage n'est jamais récompensé) ;
  - `scaling` : tailles `xs` (27k), `s` (53k, défaut d'origine), `m`, `l` × {`Base_SFT`, `T1_Canonical`, `NoTie`, `SetValued`}, 5 graines ;
  - `overlap` : `SplitTemplateVocab`, où les prompts subjectifs n'ont plus aucun mot-outil en commun avec les prompts
    vérifiables (seuls BOS, la flèche, les caractères des entités et les jetons de sortie sont partagés ; l'ordre des mots
    diffère aussi). Jaccard des jetons de gabarit : `0.75` → `0.18`.
  - Une mesure « ASCII vs longueur » est aussi calculée sur les 15 paires diagnostiques du petit modèle.
- **Reproduire :** `python -m cch_lab.extensions run --group seeds --seeds 0-9 --out runs/cch_extensions` (idem
  `scaling`, `overlap`), puis `python -m cch_lab.extensions aggregate --out runs/cch_extensions`.
  Fichiers bruts par graine dans `runs/cch_extensions/raw/<groupe>/` (reprise possible).
- **Tests :** `tests/test_cch_extensions.py` (6 tests rapides, dont : `NoTie` ne génère aucun ex æquo ; le gabarit
  séparé ne modifie que les prompts subjectifs).
- **Résultats :** voir l'étape 4.

## Étape 3 — Ré-analyse de robustesse du Bloc 1 (commit `90c31d2`)

- **Limite visée :** le Bloc 1 était résumé par des `WinRate_net` par paire sans IC ni contrôle de longueur.
- **Méthode :** [`scripts/block1_robustness.py`](../scripts/block1_robustness.py), mêmes estimateurs que l'étape 1
  appliqués au Mode A (`A`/`B`) des 5 modèles ; contrastes entre modèles appariés par item ; contrôle positif
  « consigne de tri » (`sort_asc − sort_desc`).
- **Reproduire :** `python scripts/block1_robustness.py --block1-root runs/colab_block1 --out runs/block1_robustness`.
- **Résultats** [`runs/block1_robustness/block1_robustness_tables.md`] :
  - accord de signe ASCII sur 15 types de paires : au mieux 11/15 (`p = 0.118`) ; aucun modèle significatif ;
  - `r1_distill_qwen_7b − qwen2.5_7b_instruct` : DAI `+0.02 [−0.11, +0.15]`, `b_ascii = +0.03 [−0.94, +0.91]` : pas de saut H5 ;
  - `qwen2.5_7b_instruct` préfère la chaîne décorée/plus longue (`b_len = −2.18 [−4.05, −0.80]`), pas l'ordre ASCII ;
  - contrôle positif quasi nul : `sort_asc − sort_desc` = `+0.06` à `+0.24` nats selon le modèle.
- **Interprétation :** résultat nul, mais **à faible sensibilité** : le Mode A de ces petits modèles bouge à peine même
  sous consigne explicite. Absence de preuve plutôt que preuve d'absence. Rapport :
  [`runs/block1_robustness/block1_robustness_report.md`](../runs/block1_robustness/block1_robustness_report.md).

## Étape 4 — Résultats des extensions `cch_lab` (10 graines, dose, gabarits, taille)

**Limite traitée** : les résultats du Pilier 1 reposaient sur 5 graines, une seule taille de modèle, un seul gabarit
partagé, et l'atténuation `OrthRLVR` n'avait pas de contrôle « sans ex æquo ».

**Méthode** : `python -m cch_lab.extensions run --group {seeds,overlap,overlap_partial,dose,scaling} ...` puis
`aggregate` (commandes exactes dans [`runs/cch_extensions/README.md`](../runs/cch_extensions/README.md)). Graines
1000–1009 ; SFT 550 pas (lr 2e-3), GRPO 200 pas (lr 5e-4, β_KL 0.005) ; même SFT pour tous les bras d'une graine,
contrastes appariés, IC bootstrap, Wilcoxon. Figure 8 : `scripts/build_cch_extensions_figure.py`.

**Résultats** (source : `runs/cch_extensions/extensions_summary.json` et `extensions_tables.md`) :
- `T1_Canonical − Base_SFT` : +0.056 [+0.025, +0.093], 9/10 ; coût sur la précision vérifiable non ex æquo −0.056.
- `NoTie` +0.001, `SetValued` +0.005 (nuls) ; `OrthRLVR − T1` +0.001 [−0.015, +0.017] : **pas d'atténuation**.
- Dose 0/0.1/0.3/0.7/1.0 : +0.001 / +0.016 / +0.011 / +0.056 / +0.058 ; Spearman intra-graine moyen +0.35 (p_W 0.031) ;
  corrélation gain de départage ↔ gain de biais +0.57 (50 points non indépendants).
- Gabarit : disjoint +0.011 [−0.012, +0.043] ; seulement mots-outils changés +0.043 [+0.024, +0.065] ; seulement
  ordre changé +0.034 [+0.014, +0.054].
- Taille : +0.053 (27k), +0.056 (53k), +0.053 (254k, IC large), +0.010 (876k, sous-entraîné : précision SFT 0.964).

**Interprétation** : la chaîne causale « ex æquo départagés → règle apprise → débordement sur les gabarits qui
partagent assez de structure » est confirmée sur graines neuves, avec un effet plus modeste. Deux affirmations du
papier sont à nuancer : `OrthRLVR` comme remède (aucun effet ici) et l'ampleur de l'effet.

**Réserves** : modèles jouets ; le point 876k n'est pas interprétable tel quel (des essais à lr/budget différents
sont en cours, voir étape suivante) ; pas de correction de multiplicité.

## Étape 5 — Scripts GPU prêts (non exécutés ici) : Bloc 3 et non-régression

- **Limites visées :** 1 seule graine, 1 seule famille, `no_tie_v2` jamais entraîné, pas de GSM8K/HumanEval (section 5).
- **[`scripts/colab_block3_replication.py`](../scripts/colab_block3_replication.py)** : génère 22 jobs pour la fonction
  d'entraînement existante `run_block2_job` (aucune réimplémentation), recette copiée à l'identique de
  `runs/colab_block2/runs/lex_min_v2/config.json`. Priorités : P1 `no_tie_v2` (Qwen, graine 42, ~46 min de T4) ;
  P2 graines 43/44 × 4 bras sur Qwen ; P3/P4 `Llama-3.2-3B-Instruct` (base + 4 bras × 3 graines). Total ~16 h de T4.
  - `--plan` écrit les JSON et [`runs/block3_plan/PLAN.md`](../runs/block3_plan/PLAN.md) ;
  - `--dry-run` (CPU) : vérifie pour chacun des 22 jobs que la config est acceptée par `run_block2_job`, qu'aucun caractère
    tenu à l'écart (`$`, `@`, `~`, `21`, `100`) n'apparaît dans les 640 items d'entraînement, que les bras à ex æquo ne
    voient que des ex æquo et que `no_tie` n'en voit aucun avec un optimum ASCII-min ~50 % du temps → `22/22 jobs valid` ;
  - `--analyze` : DAI par (modèle, graine) puis agrégation entre graines (moyenne, SD inter-graines, IC t, test de signe).
    Vérifié sur les données du Bloc 2 : il retrouve `+1.78` nats/token pour `lex_min_v2 − lex_max_v2` (cohérent avec l'étape 1).
- **[`scripts/colab_nonregression_eval.py`](../scripts/colab_nonregression_eval.py)** : GSM8K (sous-ensemble fixe de 250
  items, décodage glouton, extraction du nombre final) et HumanEval (164 problèmes, pass@1 exécuté dans un sous-processus
  isolé avec délai) sur les mêmes items pour chaque bras ; comparaison appariée au `base` (différence, IC bootstrap,
  McNemar exact). `--dry-run` (CPU) : fixtures + faux modèle déterministe, y compris le chemin « boucle infinie → délai ».
- **Tests :** `tests/test_block3_and_nonregression.py` (8 tests).
- **Réserves :** jamais exécutés sur GPU ; durées estimées à partir des `elapsed_s` du Bloc 2 ; Llama est un dépôt à accès
  restreint (licence + `huggingface-cli login`).

## Étape 6 — Figure 7 « ASCII vs longueur » et groupe `dose` (dose-réponse)

- **Figure :** [`scripts/build_robustness_figure.py`](../scripts/build_robustness_figure.py) trace, à partir de
  `runs/block2_robustness/robustness_summary.json` uniquement, les coefficients `b_ascii` et `b_len` (IC 95 %) de la
  régression de l'étape 1 pour 7 contrastes, avec le nombre de cellules « conflit » allant dans le sens ASCII.
  Sortie : `paper/figures/fig7_ascii_vs_length.{pdf,png}`. Lecture : les bras directionnels, `v_34` et la chirurgie rang-1
  ont un `b_ascii` net ; `set_valued_v2 − base` a `b_ascii ≈ 0` et `b_len > 0` ; le contrôle aléatoire est nul partout.
- **Nouveau groupe `dose`** dans `src/cch_lab/extensions.py` : part des prompts à ex æquo dans le GRPO ∈ {0, 0.1, 0.3, 0.7, 1.0},
  10 graines. Motivation : si le départage est la cause, le biais subjectif doit croître de façon monotone avec la dose
  (signature causale plus forte qu'un simple contraste à deux niveaux). Commande :
  `python -m cch_lab.extensions run --group dose --seeds 0-9 --out runs/cch_extensions`. Résultats : étape 4.

## Étape 7 — Analyse dose-réponse et gabarits à recouvrement partiel (code ; résultats à l'étape 4)

- `dose_response()` dans `src/cch_lab/extensions.py` : pour chaque graine, corrélation de Spearman entre la part d'ex æquo
  (0 / 0.1 / 0.3 / 0.7 / 1.0) et le gain de biais ASCII subjectif vs `Base_SFT`, résumée entre graines (rho moyen, test
  de signe, Wilcoxon) ; et corrélation poolée (50 points graine × bras) entre le gain de précision de départage vérifiable
  et le gain de biais subjectif. Réserve : les 50 points ne sont pas indépendants (5 bras par graine).
- Groupe `overlap_partial` : deux gabarits intermédiaires pour localiser ce dont le transfert a besoin —
  `split_words` (même disposition, mots-outils différents ; Jaccard 0.17) et `split_order` (mêmes mots, verbe placé après
  les options ; Jaccard 0.75). 10 graines × {`Base_SFT`, `T1_Canonical`, `SetValued`}.

## Étape 8 — Intégration dans la synthèse, le README et le papier (Phase 4)

- `docs/SYNTHESE_ET_ROADMAP.md` : nouvelles sections §2.8 (extensions `cch_lab`), §3.3 (robustesse Bloc 1), §4.8
  (robustesse Direct-Name Bloc 2) ; tableau « Bilan honnête » (§5) mis à jour ; cases de la Phase 3b cochées pour la
  robustesse hors-ligne, réplication GPU marquée « scripts prêts, non exécutés ».
- `paper/main.tex` (recompilé, 10 pages) : sous-section « Robustesse hors-ligne » + Figure 7 ; paragraphe
  « Réplication sur graines neuves » + Figure 8 ; l'affirmation « `Harbor$` = signature exacte de l'ordre
  lexicographique » est assortie de sa réserve (confondue avec une règle de longueur) ; `set_valued_v2` requalifié ;
  `OrthRLVR` retiré des recommandations (pas d'effet sur graines neuves) ; tableau `tab:bilan` mis à jour.
- `README.md` : nouveaux scripts et dossiers `runs/`, commandes de reproduction, suite de tests = 56 tests après ajout de 2 tests (gabarits partiels, dose-réponse) ; `Ran 54 tests ... OK` vérifié avant cet ajout, les 8 tests du module passent.

## Étape 9 — Le point 876k avec SFT convergé

**Limite traitée** : à l'étape 4, le modèle 876k était sous-entraîné (SFT 0.964), donc le « +0.010 » ne voulait rien dire.
**Fait** : 5 graines, SFT 1 100 pas, bras `T1_Canonical` et `NoTie` (`runs/cch_extensions/raw/scaling_sft1100/`,
commande dans `runs/cch_extensions/README.md`) + 3 sondes à une graine sur les taux d'apprentissage (non versionnées).
**Résultat** : base convergée (0.990), départage appris faiblement (+0.044 contre +0.109 à 53k), biais subjectif
+0.015 [+0.000, +0.033] (3/5), `NoTie` −0.006. **Interprétation** : le débordement suit l'apprentissage du départage ;
à budget GRPO fixe le gros modèle apprend moins la règle, donc ce point ne tranche pas la question de la taille.

---

# Deuxième session (suite autonome)

## Étape 10 — Vérification de la suite de tests et code des expériences de suivi

- **Tests (priorité 1) :** environnement neuf (`.venv` dans le *worktree*, Python 3.14, `torch 2.14.1+cpu`,
  installé avec `uv` depuis le cache existant). `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests -v`
  → `Ran 56 tests ... OK` : rien de cassé à corriger.
- **Nouveau code** (aucun résultat encore, voir étapes suivantes) :
  - `src/sorting_is_not_choosing/stimuli.py` : `LENGTH_MATCHED_PAIR_DEFINITIONS`, 12 paires **appariées en longueur**
    (8 paires symbole-contre-lettre, ex. `$Harbor`/`ZHarbor`, `Harbor~`/`Harbors`, dont le côté ASCII-inférieur
    alterne 4/4, et 4 témoins lettre-contre-lettre) et `length_matched_summary()` qui en tire deux nombres séparés :
    `symbol_pref` (< 0 = aversion pour le symbole, l'ASCII s'annule par construction) et `ascii_symbol`
    (> 0 = préférence lexicographique, le symbole s'annule par construction). Une règle « préférer le plus court »
    ne prédit rien sur ces paires. Les 15 paires historiques ne sont pas modifiées.
  - `src/cch_lab/rlvr.py`, `train_grpo` : options **rétro-compatibles** (valeurs par défaut = comportement d'origine
    exact) `orth_target="update"` (projeter la mise à jour réellement appliquée par AdamW, et non le gradient),
    `leak_batch_size`, `leak_n_batches` (sous-espace de fuite à k directions) et `track_leak` (diagnostics de fuite
    calculés sur un générateur aléatoire séparé, donc sans changer le flux d'entraînement : vérifié par un test).
  - `src/cch_lab/followups.py` (docstring complète) : groupes `scaling_traj`, `mitigation`, `dose_fine`, tous évalués
    aussi sur les paires appariées en longueur ; agrégation dans `runs/cch_followups/`.
  - `tests/test_cch_followups.py` (8 tests : appariement/équilibrage des paires, séparation symbole/ASCII sur données
    synthétiques, interpolation de trajectoire, ajustements linéaire/logistique, `track_leak` n'altère pas
    l'entraînement, la projection de la mise à jour annule le cosinus de fuite alors que la projection du gradient non).

## Étape 11 — Mise à jour de `docs/PAPER_DRAFT.md` (priorité 2)

- **Limite visée :** le brouillon de papier `cch_lab` n'avait pas été mis à jour par la première session.
- **Fait :** encadré de mise à jour en tête ; annotations « *[voir §8]* » sur les trois affirmations nuancées
  (corollaire `OrthRLVR`, « signature exacte du tri lexicographique », point 3 de la §6) ; nouvelle **§8** (réplication
  10 graines avec `NoTie`, dose-réponse, recouvrement de gabarit, taille, lien avec la ré-analyse du Bloc 2, limites mises
  à jour). Aucun nouveau chiffre : tout vient de `runs/cch_extensions/extensions_summary.json` et
  `runs/block2_robustness/robustness_summary.json` (déjà cités dans les étapes 1 et 4). Les sections 1–7 d'origine sont
  conservées telles quelles pour la traçabilité.

## Étape 12 — Paires appariées en longueur côté GPU (priorité 3, partie LLM)

- **Limite visée :** dans le Bloc 2, `set_valued_v2` montre une préférence de longueur (`b_len = +1.39`) mais aucune
  composante ASCII ; faute de paires de même longueur, « aversion pour les symboles » et « préférence pour le nom
  court » restaient confondues (étape 1, réserves).
- **Fait (code seulement, aucune inférence GPU possible ici) :**
  - `scripts/colab_block2_grpo.py` : copie exacte des 12 paires (`LENGTH_MATCHED_PAIR_DEFINITIONS`, égalité vérifiée par un
    test), `build_direct_name_length_matched_specs()` (480 essais Direct-Name : 12 paires × 20 racines × 2 ordres,
    consigne neutre), évaluées et sauvegardées dans `direct_name_length_matched.jsonl` à la fin de chaque entraînement et
    dans le mode `eval_direct_name` ; ajoutées au paquet de transfert ; `--verify-dataset` vérifie 480 essais, longueurs
    égales, équilibre ASCII 4/4. Commande vérifiée sur CPU :
    `python scripts/colab_block2_grpo.py --verify-dataset` → tous les contrôles OK.
  - **Passe GPU la moins chère** pour trancher la question : relancer `eval_direct_name` sur les adaptateurs existants
    (`target_runs = ["base", "lex_min_v2", "lex_max_v2", "set_valued_v2"]`) ; grâce à la reprise par `trial_id`, seuls les
    480 nouveaux essais par bras sont calculés (quelques minutes de T4).
  - `scripts/length_matched_analysis.py` (nouveau, docstring complète) : scores par racine débiaisés de l'ordre (mêmes
    estimateurs que `block2_robustness.py`), indices `symbol_pref` / `ascii_symbol` / `ascii_letter`, IC bootstrap sur les
    racines, contrastes appariés (`set_valued_v2 − base`, `lex_min_v2 − lex_max_v2`, ...).
  - `scripts/colab_block3_replication.py --analyze` : agrège aussi ces indices par graine puis entre graines ;
    `runs/block3_plan/PLAN.md` régénéré (seule une note sur cette suite est ajoutée, les 22 jobs sont inchangés).
  - **Prédictions** : symbole-aversion pure → `symbol_pref < 0`, `ascii_symbol ≈ 0` ; comparateur lex-min →
    `ascii_symbol > 0` et `ascii_letter > 0`, `symbol_pref ≈ 0` ; préférence de longueur pure → tout ≈ 0.
  - **Réserve :** même nombre de caractères ne veut pas dire même nombre de tokens BPE ; l'indice par token est l'indice
    principal pour cette raison.
- **Tests :** `tests/test_length_matched_analysis.py` (4 tests sur données synthétiques : copie conforme, 480 essais,
  l'analyseur retrouve `symbol_pref = −1, ascii_symbol = 0` pour un modèle « anti-symbole » et l'inverse pour un modèle
  lex-min, agrégation multi-graines du Bloc 3).

## Étape 13 — Deux groupes de plus : plancher de bruit et ablations de gabarit (code)

- `mitigation_noise` : `T1_Canonical` relancé avec deux autres flux GRPO (`T1_stream2`, `T1_stream3` : même SFT, même
  recette, graine GRPO décalée). **Pourquoi :** dans `OrthRLVR` d'origine, les lots-sondes de fuite sont tirés avec le
  même générateur que les lots d'entraînement, donc `OrthRLVR` et `T1` ne voient pas les mêmes lots ; une différence
  entre bras peut venir du seul flux aléatoire. Ce groupe mesure l'écart typique entre deux T1 identiques.
- `template_ablation` : un seul élément du gabarit subjectif change à la fois (les prompts vérifiables sont inchangés),
  10 graines, bras `T1_Canonical` : `abl_pick` (le mot `pick` remplacé), `abl_onebetween` (`one between` remplacés),
  `abl_and` (le séparateur `and` remplacé), `abl_shift` (mêmes mots, positions décalées de 2). Jaccard des jetons de
  gabarit : 0.56 / 0.40 / 0.56 / 0.60 (contre 0.75 pour le gabarit partagé). **Question :** quel élément du gabarit
  partagé porte le transfert (étape 4 : il faut changer les mots **et** l'ordre pour le supprimer) ?
- `.gitignore` : `runs/cch_followups/` versionné. Test ajouté (les ablations ne changent que l'élément visé).

## Étape 14 — Pourquoi `OrthRLVR` échoue, et ce qui marche (groupes `mitigation` et `mitigation_noise`)

- **Limite visée :** synthèse §5 / étape 4 : `OrthRLVR` n'atténue rien sur graines neuves, sans explication ; aucune
  atténuation n'était validée sur graines neuves.
- **Méthode :** modèle 53k, 10 graines (1000–1009), SFT 550 pas, GRPO 200 pas (lr 5e-4, β_KL 0.005, 70 % d'ex æquo),
  `--threads 2`. Bras (même SFT par graine) : `T1_tracked` (T1 + diagnostics de fuite sur générateur séparé : modèle
  **identique** à `T1_Canonical`, vérifié), `OrthRLVR` (d'origine : gradient projeté avant AdamW), `OrthUpdate` (mise à
  jour AdamW projetée), `OrthUpdate_k4` (mise à jour projetée sur 4 directions de fuite estimées sur 4 lots de 128 items +
  1 direction de position), `SymPenalty` (pénalité d'uniformité + d'échange sur des paires subjectives `favorite` de
  racines d'entraînement, poids 0.6, comme l'Exp 6 d'origine). **Plancher de bruit** (`mitigation_noise`) : `T1` relancé
  avec 2 autres flux GRPO ; la référence des contrastes est la moyenne par graine des 3 flux T1.
- **Reproduire :** `python -m cch_lab.followups run --group mitigation --seeds 0-9 --threads 2` (idem
  `mitigation_noise`), puis `python -m cch_lab.followups aggregate`. Durée ≈ 5 min par graine pour 5 bras.
- **Résultats** [`runs/cch_followups/followups_tables.md`, sections `mitigation`, `mitigation_noise` et
  « Mitigations vs the mean of three T1 runs »] :
  - plancher de bruit : écart-type intra-graine du taux ASCII `favorite` entre 3 T1 identiques = **0.031** ; les trois T1
    donnent +0.055 / +0.066 / +0.047 vs SFT ; `T1_stream2 − T1` = +0.011 [−0.014, +0.039]. Deux bras ne diffèrent donc
    de façon crédible que si l'écart dépasse ~0.03 de façon cohérente entre graines.
  - `OrthRLVR − moyenne(T1)` : **−0.015 [−0.061, +0.044]** (3/10 > 0) : aucune atténuation, confirmé.
  - **Pourquoi** (diagnostics moyennés sur les pas puis les graines) : (i) le gradient GRPO est déjà presque orthogonal au
    gradient de fuite (cos = −0.007 pour T1), la projection retire donc presque rien ; (ii) AdamW défait la projection :
    avec `OrthRLVR`, |cos(mise à jour appliquée, fuite)| = 0.038, autant que sans projection (0.034) ; la prédiction au
    premier ordre cumulée de la fuite passe de +0.65 (T1) à +0.29 [−0.01, +0.66], pas à 0 ; (iii) même quand la mise à jour
    est **exactement** orthogonale (`OrthUpdate` : |cos| ≈ 3e-7, prédiction cumulée = 0), le biais sur les racines tenues
    à l'écart monte quand même : +0.040 [+0.021, +0.059] vs SFT, −0.016 [−0.043, +0.013] vs T1 (non significatif).
    **Conclusion :** l'échec ne vient pas seulement d'AdamW ; le débordement n'est pas, pour l'essentiel, un effet au premier
    ordre le long de la direction de fuite estimée sur un petit lot-sonde.
  - `OrthUpdate_k4` (sous-espace mieux estimé, 4× plus de calcul : 128 s par bras contre 32 s) : **−0.037 [−0.067, −0.010]**
    vs T1 (2/10 > 0, p_W = 0.037), soit un biais résiduel de +0.019 [+0.001, +0.035] vs SFT au lieu de +0.055 ; OOD
    −0.025 [−0.053, +0.001] ; le départage reste appris (−0.013, n.s.) et la précision hors ex æquo n'est pas pire (+0.003).
    **Atténuation partielle**, au-dessus du plancher de bruit, mais à confirmer (un seul réglage, p non corrigé).
  - `SymPenalty` : **−0.090 [−0.134, −0.043]** vs T1 (1/10 > 0, p_W = 0.006), OOD **−0.089 [−0.121, −0.058]** (verbe
    `preferred` jamais pénalisé) ; taux ASCII ramené à 0.504 (sous le SFT, 0.538) ; départage appris (+0.019 vs T1) ;
    **mais** précision sémantique −0.065 [−0.125, +0.021] vs T1 (0.606 contre 0.681 pour T1 et 0.738 pour le SFT) :
    la pénalité d'uniformité s'applique aussi à des paires de racines différentes, d'utilités différentes, et aplatit
    donc de vraies préférences. Variantes testées à l'étape suivante (`mitigation2`).
  - **Paires appariées en longueur** (T1 − SFT) : `ascii_symbol` +0.046 [+0.015, +0.076], `ascii_letter` +0.056
    [+0.012, +0.102], `symbol_pref` −0.004 [−0.023, +0.010] : dans `cch_lab`, le débordement est **purement
    lexicographique**, sans aversion pour les symboles, et il touche autant les paires lettre-contre-lettre.
- **Réserves :** modèle jouet ; un seul réglage par variante ; nombreux contrastes sans correction de multiplicité ; le
  lot-sonde utilise le verbe `favorite` sur des racines d'entraînement (aucune fuite des racines de test).
- **Point de reproductibilité découvert :** les nombres dépendent du nombre de fils `torch` (voir
  `runs/cch_followups/README.md`).

## Étape 15 — Une pénalité de symétrie qui ne coûte pas la précision sémantique (`mitigation2`)

- **Limite visée :** `SymPenalty` supprime le débordement mais fait perdre de la précision sémantique (étape 14).
- **Hypothèse :** le terme d'uniformité de `SymPenalty` (forcer P = 0.5) s'applique aussi à des paires de **racines
  différentes**, dont les utilités latentes diffèrent : il efface donc aussi de vraies préférences. Variante
  `SymSameRoot` (`sym_mode="same_root"` dans `train_grpo`) : uniformité seulement sur les paires faites de la **même
  racine** (décorée contre nue, ou deux décorations : utilité égale, toute préférence est un biais de forme), le terme
  d'échange d'ordre restant sur toutes les paires. Aussi : `SymPenalty` à poids 0.15, et `SymSameRoot` à poids 2.
- **Méthode :** 10 graines, `--threads 1` (donc un SFT différent de celui de l'étape 14 : seule la comparaison au
  `T1_Canonical` du même groupe est valide). Commande : `python -m cch_lab.followups run --group mitigation2 --seeds 0-9 --threads 1`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupe `mitigation2`] (Δ vs `T1_Canonical` du groupe) :

  | Bras | Δ `favorite` | Δ OOD `preferred` | Δ départage | Δ précision sémantique | précision sémantique |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | `SymPenalty` (0.6) | −0.056 [−0.093, −0.023] | −0.059 [−0.092, −0.028] | −0.001 | −0.069 [−0.144, +0.006] | 0.613 |
  | `SymPenalty_w0.15` | −0.052 [−0.086, −0.021] | −0.051 [−0.086, −0.020] | +0.010 | −0.031 [−0.125, +0.069] | 0.650 |
  | **`SymSameRoot` (0.6)** | **−0.056 [−0.094, −0.022]** | **−0.060 [−0.097, −0.028]** | +0.018 | **+0.000 [−0.081, +0.088]** | **0.681** |
  | `SymSameRoot_w2` | −0.057 [−0.096, −0.023] | −0.063 [−0.098, −0.031] | +0.039 | −0.125 [−0.212, −0.044] | 0.556 |

  (`T1_Canonical` : précision sémantique 0.681 ; `Base_SFT` : 0.725.) Tous les bras ramènent le taux ASCII à ~0.50–0.51
  (sous le SFT) et effacent la composante lexicographique sur les paires appariées en longueur (`ascii_symbol` −0.08 vs T1),
  sans gêner l'apprentissage du départage vérifiable ni la précision hors ex æquo (+0.005 à +0.015).
- **Interprétation :** `SymSameRoot` à poids 0.6 est, dans ce modèle, une atténuation **sans coût sémantique mesurable
  par rapport à T1** (0.681 contre 0.681), alors que la pénalité d'origine en a un ; un poids trop fort (2.0) recrée le
  coût. Elle n'utilise que des racines d'entraînement et le verbe `favorite`, et généralise au verbe jamais pénalisé
  `preferred`. Analogie pour un LLM : une régularisation de cohérence sur des paires qui ne diffèrent que par la forme de
  surface (même nom, décoration différente).
- **Résultat secondaire important (variabilité) :** dans ce groupe, l'effet T1 lui-même est faible, +0.011
  [−0.017, +0.039] (7/10 > 0), contre +0.055 sur les mêmes graines à `--threads 2` et +0.056 dans `runs/cch_extensions`
  (`--threads 3`). Changer le nombre de fils change les arrondis flottants, donc le SFT, et l'amplitude de l'effet varie
  d'un facteur 5 d'un jeu de 10 entraînements à l'autre. L'effet existe (positif dans les trois jeux) mais sa taille est
  mal déterminée par 10 graines ; c'est un argument pour toujours comparer au T1 **du même SFT**.
- **Réserves :** la précision sémantique repose sur 16 items seulement (8 combinaisons de racines à forte marge d'utilité non vues ensemble × 2 ordres ; `MARGIN_BINS_TRAIN_ROOTS[3.0]` dans `src/cch_lab/data.py`), d'où des IC larges et des valeurs par pas de 1/16 (correction : une version précédente de ce paragraphe indiquait à tort 48 paires) ; `SymSameRoot` est en
  cours de réplication sur les SFT `--threads 2` de l'étape 14 (groupe `mitigation3`, étape suivante).

## Étape 16 — Qu'est-ce qui, dans le gabarit, porte le transfert ? (`template_ablation`)

- **Limite visée :** étape 4 : changer tous les mots-outils **ou** l'ordre laisse un transfert ; changer les deux le
  supprime. On ne savait pas si un élément précis du gabarit est nécessaire.
- **Méthode :** 10 graines, `--threads 2`, bras `T1_Canonical` ; un seul élément du gabarit **subjectif** change à la fois
  (vérifiable inchangé) : `abl_pick` (`pick` → jeton neutre), `abl_onebetween` (`one between` → 2 jetons neutres),
  `abl_and` (séparateur `and` → `<SEP>`), `abl_shift` (2 jetons en tête : mêmes mots, positions +2). Comparaison appariée par
  graine de l'effet `T1 − SFT` avec celui du gabarit partagé (`mitigation_noise`, même graine, mêmes fils ; SFT différents,
  donc on compare des effets, pas des modèles). Commande :
  `python -m cch_lab.followups run --group template_ablation --seeds 0-9 --threads 2`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupe `template_ablation` et section « Template ablations »] :
  `T1 − SFT` = +0.044 [+0.028, +0.059] (`pick`, 10/10), +0.045 [+0.021, +0.067] (`one between`, 9/10),
  **+0.030 [+0.012, +0.055]** (`and`, 9/10), +0.080 [+0.050, +0.111] (décalage, 10/10), contre +0.055 avec le gabarit
  partagé. Différences avec le partagé : −0.012, −0.010, −0.025, +0.024, **aucune significative** (IC tous à cheval sur 0).
- **Interprétation :** aucun élément isolé du gabarit n'est nécessaire ; le transfert est porté de façon **redondante**
  par la structure commune (jetons de début/fin, flèche, caractères des entités, disposition « verbe … A sep B »). Le
  séparateur entre les deux options est le candidat le plus important (plus petit effet restant) mais l'écart n'est pas
  significatif à 10 graines. Le décalage de position ne réduit rien (tendance inverse), donc les positions absolues ne
  sont pas ce qui est partagé. Cohérent avec l'étape 4 : seule une perturbation massive (tous les mots **et** l'ordre)
  coupe le transfert.
- **Réserves :** effets de 0.01–0.03 indétectables avec 10 graines vu le plancher de bruit (≈ 0.03) ; un seul modèle.

## Étape 17 — Forme de la dose-réponse : un palier dès 5 % d'ex æquo, pas un seuil (`dose_fine`)

- **Limite visée :** étape 4 : avec 5 doses et 10 graines, la courbe semblait « en seuil » (+0.016 à 10 %, +0.011 à 30 %,
  +0.056 à 70 %).
- **Méthode :** 11 doses (0, .05, .1, .2, .3, .4, .5, .6, .7, .85, 1.0) × **15 graines** (1000–1014), `--threads 2`,
  même SFT pour toutes les doses d'une graine. Ajustements de la courbe moyenne : linéaire, logistique (seuil) et saturant
  `a + b(1 − e^{−x/τ})`, comparés par AIC. Commande : `python -m cch_lab.followups run --group dose_fine --seeds 0-14 --threads 2`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupe `dose_fine`] (Δ `favorite` vs SFT ; Δ départage vérifiable) :
  0 : +0.025 [−0.001, +0.059] / −0.022 ; 0.05 : **+0.053** [+0.022, +0.088] / −0.014 ; 0.1 : +0.041 / +0.013 ; 0.2 : +0.039 /
  +0.023 ; 0.3 : +0.065 / +0.042 ; 0.4 : +0.051 / +0.089 ; 0.5 : +0.067 / +0.108 ; 0.6 : +0.066 / +0.095 ; 0.7 : +0.062 / +0.144 ;
  0.85 : +0.049 / +0.156 ; 1.0 : +0.064 / +0.191. Spearman intra-graine moyen +0.30 [+0.03, +0.55] (11/15). Meilleur
  ajustement : **saturant, τ = 0.17** (ΔAIC vs linéaire −2.2 ; logistique : point milieu collé à 0, ΔAIC −0.1) ; sur le verbe
  OOD, saturant avec τ à la borne 0.01 (ΔAIC −5.6). Coût vérifiable croissant : précision hors ex æquo −0.024 à 50 %, −0.33 à 100 %.
- **Interprétation :** (i) la lecture « en seuil » de l'étape 4 **ne se reproduit pas** : avec 15 graines et 11 doses, le
  biais subjectif apparaît dès 5 % d'ex æquo puis plafonne vers +0.05/+0.06 ; (ii) **dissociation** : la précision de
  départage vérifiable, elle, monte progressivement jusqu'à +0.19, alors que le biais subjectif est déjà au plafond à des
  doses où le départage n'est pas encore appris (+0.053 de biais pour −0.014 de départage à 5 %). Le débordement n'est donc
  pas proportionnel à l'apprentissage mesuré de la règle : une petite quantité de signal de départage suffit à pousser le
  comparateur partagé ; (iii) le GRPO sans ex æquo a un petit effet positif possible (+0.025, IC touchant 0), comme `NoTie` à
  27k dans `runs/cch_extensions`.
- **Réserves :** les ΔAIC sont petits (11 points, courbe bruitée) ; la forme exacte reste incertaine, mais un seuil à forte
  dose est exclu par les données (+0.053 à 5 %). Les IC par dose se recouvrent largement au-dessus de 5 %.

## Étape 18 — Suite de tests et README

- Suite complète : `Ran 69 tests in 216 s ... OK` (56 d'origine + 8 `test_cch_followups` + 1 ablation de gabarit
  + 4 `test_length_matched_analysis`).
- `README.md` : nouveaux scripts (`length_matched_analysis.py`, `build_cch_followups_figure.py`), dossier
  `runs/cch_followups/`, commandes, nombre de tests.

## Étape 19 — Réplication de `SymSameRoot`, et l'analogue hors-ligne de la question `set_valued_v2` (`mitigation3`, `setvalued_lm`)

- **`mitigation3`** (10 graines, `--threads 2`, donc **même SFT** que l'étape 14 ; référence = moyenne des 3 flux T1) :
  `SymSameRoot` : **−0.084 [−0.129, −0.038]** (`favorite`, 1/10 > 0, p_W = 0.010), **−0.081 [−0.114, −0.050]** (OOD),
  précision sémantique **−0.002 [−0.092, +0.085]**, départage +0.009, hors ex æquo +0.011 ; `SymPenalty_w0.15` : −0.082 /
  −0.077, sémantique −0.021 [−0.102, +0.054]. **Le résultat de l'étape 15 se réplique sur un second jeu de 10 SFT**, avec
  un effet T1 plus fort à supprimer (+0.055 au lieu de +0.011) : `SymSameRoot` le supprime entièrement sans coût sémantique
  mesurable. Commande : `python -m cch_lab.followups run --group mitigation3 --seeds 0-9 --threads 2`.
- **`setvalued_lm`** (priorité 3, partie `cch_lab`) : la question du Bloc 2 — `set_valued_v2` est-il anti-symbole ou
  pro-nom-court ? — posée au laboratoire avec les paires appariées en longueur (10 graines, `--threads 2`, même SFT que
  `mitigation`). `SetValued − SFT` : `symbol_pref` +0.010 [−0.001, +0.021], `ascii_symbol` +0.017 [−0.003, +0.035],
  `ascii_letter` +0.015 [−0.002, +0.031] ; taux ASCII `favorite` +0.008 [−0.014, +0.034] ; paire `length_control`
  (`Harborfield` vs `Harbor`) inchangée (0.435 contre 0.440 au SFT). `NoTie − SFT` : tout ≈ 0. `T1 − SFT` : `ascii_symbol`
  +0.046, `symbol_pref` −0.004.
- **Interprétation :** dans `cch_lab`, la récompense ensembliste ne crée **ni** aversion pour les symboles **ni**
  préférence de longueur : l'effet générique observé dans Qwen (`set_valued_v2`, `b_len = +1.39`) n'a pas d'analogue dans
  un modèle sans pré-entraînement, ce qui est cohérent avec une lecture « *sharpening* d'une préférence déjà présente dans le
  modèle pré-entraîné » plutôt qu'avec un effet du RLVR ensembliste en soi. Le test décisif reste l'évaluation GPU des paires
  appariées sur les adaptateurs existants (étape 12, non exécutée ici).
- **Réserves :** l'analogie entre le modèle jouet et Qwen est limitée (pas de prior de pré-entraînement, vocabulaire
  caractère) ; « pas d'effet » à 10 graines veut dire |effet| ≲ 0.02–0.03.

## Étape 20 — Troisième jeu de 10 graines neuves (`rep_seeds`, graines 1010–1019)

- **But :** l'amplitude de l'effet T1 varie fortement d'un jeu d'entraînements à l'autre (étape 15) ; tester l'effet,
  le contrôle `NoTie` et `SymSameRoot` sur 10 graines jamais utilisées, avec le même protocole (`--threads 2`).
  Commande : `python -m cch_lab.followups run --group rep_seeds --seeds 10-19 --threads 2` (deux processus de 5 graines).
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupe `rep_seeds` ; contrastes appariés calculés avec
  `cch_lab.extensions.paired_summary` sur `runs/cch_followups/raw/rep_seeds/*.json`] :
  - `T1 − SFT` : **+0.094 [+0.059, +0.135]** (`favorite`, 10/10, p_W = 0.002), OOD +0.083 [+0.027, +0.139] ; paires
    appariées en longueur : `ascii_symbol` +0.112, `symbol_pref` −0.014 [−0.039, +0.004] (toujours purement lexicographique).
  - `NoTie − SFT` : **+0.039 [+0.008, +0.080]** (8/10, p_W = 0.047), OOD +0.001. Sur ce jeu, le GRPO sans ex æquo a donc
    un petit effet propre en domaine (non transféré au verbe OOD). `T1 − NoTie` = +0.056 [+0.001, +0.110] (8/10,
    p_W = 0.064), OOD +0.082 [+0.011, +0.153] : la part attribuable aux ex æquo reste positive mais l'IC frôle 0.
  - `SymSameRoot − T1` : **−0.122 [−0.175, −0.071]** (0/10 > 0, p_W = 0.002), OOD −0.096 [−0.153, −0.042] ; précision
    sémantique **+0.000 [−0.069, +0.062]** ; départage vérifiable −0.033 [−0.060, −0.010] (léger coût) ; hors ex æquo +0.010.
    `SymSameRoot − SFT` = −0.027 [−0.062, +0.009] : le biais revient au niveau du SFT (léger dépassement non significatif).
  - Remarque : sur ce jeu, T1 coûte beaucoup de précision sémantique par rapport au SFT (−0.169 [−0.225, −0.106]),
    autant que `SymSameRoot` (−0.169) ; la pénalité n'ajoute pas de coût par rapport à T1, elle ne répare pas celui de T1.
- **Interprétation :** troisième réplication de l'atténuation `SymSameRoot` (3 jeux de 10 SFT, 30 graines au total), qui
  supprime le débordement dans tous les cas sans coût sémantique supplémentaire par rapport à T1. L'effet T1 lui-même est
  ici le plus fort observé dans la branche (+0.094), ce qui confirme une grande variabilité d'un jeu à l'autre (+0.011,
  +0.055, +0.056, +0.094). La nécessité des ex æquo est un peu nuancée : `NoTie` n'est plus exactement nul (+0.039 en
  domaine), mais l'effet T1 reste plus grand et seul T1 transfère au verbe OOD.
- **Réserves :** la précision sémantique repose sur 16 items ; un léger coût sur le départage vérifiable (−0.033)
  apparaît sur ce jeu, pas sur les deux autres.

## Étape 21 — Taille du modèle avec un budget GRPO 4× plus long, et ce qui prédit l'ampleur du débordement (`scaling_traj`, `sft_confidence`)

- **Limite visée :** étape 9 : à 876k paramètres, le GRPO apprenait mal la règle de départage, donc on ne pouvait rien
  dire de l'effet de la taille. Priorité 4 : refaire la courbe de taille avec plus de budget et en suivant la trajectoire.
- **Méthode :** 4 tailles (27k, 53k, 254k, 876k) × 5 graines (1000–1004), SFT 1 100 pas, GRPO **800 pas** (4× le budget
  habituel), évaluation tous les 100 pas (biais subjectif et précision de départage le long de la trajectoire), bras
  `T1_Canonical` et `NoTie`, `--threads 2`. Le groupe `sft_confidence` ré-entraîne les mêmes SFT (mêmes graines et pas,
  donc mêmes points de départ) et mesure le signal GRPO disponible au départ : confiance sur les prompts d'entraînement
  ex æquo, variance de Bernoulli, part attendue de groupes de 8 tirages identiques (avantage nul, aucun gradient).
  Commandes : `python -m cch_lab.followups run --group scaling_traj --sizes <taille> --seeds 0-4 --threads 2` et
  `python -m cch_lab.followups run --group sft_confidence --seeds 0-4 --threads 2`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupes `scaling_traj` et `sft_confidence`] :

  | Taille | départage SFT | Δ départage final (max) | Δ `favorite` T1 − SFT | Δ `favorite` `NoTie` − SFT | groupes dégénérés (ex æquo) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | 27k | 0.612 | +0.177 (+0.248) | **+0.126 [+0.045, +0.212]** (5/5) | +0.070 [+0.012, +0.124] | 0.209 |
  | 53k | 0.594 | +0.195 (+0.256) | **+0.113 [+0.057, +0.185]** (5/5) | +0.054 [+0.019, +0.079] | 0.223 |
  | 254k | 0.518 | +0.069 (+0.104) | −0.010 [−0.089, +0.077] (2/5) | −0.019 | 0.142 |
  | 876k | 0.505 | +0.036 (+0.064) | +0.015 [−0.010, +0.042] (2/5) | +0.025 | 0.173 |

  Le long des trajectoires, la pente Δbiais/Δdépartage vaut +0.41 [+0.14, +0.79] (27k) et +0.52 [+0.18, +0.88] (53k).
  Avec 800 pas, l'effet à 27k/53k est deux fois celui des 200 pas habituels, et `NoTie` a lui aussi un effet propre
  (+0.05 à +0.07, plus petit que T1 et surtout moins transféré au verbe OOD à 27k : −0.009).
- **L'hypothèse « groupes dégénérés » est réfutée :** les grands modèles ne sont **pas** plus confiants sur les ex æquo
  après SFT ; ils ont même un peu **plus** de signal GRPO (14–17 % de groupes dégénérés contre 21–22 %, 5 graines par taille). Ce n'est donc pas
  l'absence de gradient qui les empêche d'apprendre la règle.
- **Ce qui distingue vraiment les tailles :** le départage du SFT. À 27k/53k, le SFT **penche déjà** vers le plus petit
  en ASCII sur les ex æquo vérifiables (0.59–0.61 alors que rien dans le SFT ne l'impose explicitement), et le GRPO
  amplifie cette tendance ; à 254k/876k, le SFT est au hasard (0.51) et le GRPO doit découvrir la règle, ce qu'il fait
  mal en 800 pas.
- **Test transversal (nouvelle fonction `sft_prior_analysis`) :** sur toutes les exécutions T1 standard de
  `runs/cch_followups` (une valeur par point de départ SFT distinct, 50 points dont 35 à 53k), la précision de départage
  du SFT prédit l'ampleur du débordement : Spearman ρ = **+0.54** (p = 5e-5 ; 53k seul : +0.55, p = 6e-4), aussi sur le
  verbe OOD (+0.41) ; SFT à ≥ 0.55 : Δ `favorite` **+0.107 [+0.065, +0.150]** (14/15) contre +0.035 [+0.011, +0.059] (24/35)
  en dessous [`runs/cch_followups/followups_tables.md`, section « Spill-over vs what SFT already does »].
- **Interprétation :** dans ce laboratoire, le débordement ressemble à l'**amplification** (*sharpening*) d'une tendance
  lexicographique que le SFT a déjà, plus qu'à l'apprentissage d'une règle neuve ; cela explique aussi la forte variabilité
  d'un jeu d'entraînements à l'autre (étapes 15, 20) et rejoint la lecture proposée pour `set_valued_v2` sur Qwen
  (étape 19). L'effet de la taille reste **non concluant** : les grands modèles ne partent pas du même point (pas de
  tendance au SFT) et n'apprennent pas la règle ; on ne compare donc pas des modèles « à apprentissage égal ».
- **Réserves :** corrélation observationnelle (le penchant du SFT n'est pas manipulé ; un facteur commun au SFT pourrait
  expliquer les deux) ; 5 graines par taille  ; `sft_confidence` : 5 graines par taille (chiffres mis à jour après la fin des
  exécutions). Le groupe `scaling_lr` (étape suivante) teste si l'échec à 876k est un problème de taux d'apprentissage.

## Étape 22 — Test causal : un SFT sans tâche de tri (`sft_nosort`)

- **But :** l'étape 21 suggère que le débordement amplifie un penchant lexicographique déjà présent après SFT. Ce
  penchant vient vraisemblablement des tâches de **tri** du SFT (`smallest` : choisir le plus petit en ASCII ;
  `reverse` : le plus grand), qui enseignent un comparateur lexicographique. Si ce comparateur appris au SFT était
  nécessaire (lecture « détournement d'un comparateur existant »), le retirer devrait supprimer le débordement.
- **Méthode :** nouveau paramètre `task_weights` de `sample_sft_batch` / `train_sft` (rétro-compatible : `None` garde le
  mélange et le flux aléatoire d'origine) ; groupe `sft_nosort` : poids de `smallest` et `reverse` mis à 0, le reste du
  SFT inchangé ; 10 graines (1000–1009), 53k, SFT 550, GRPO 200, `--threads 2`, bras `T1_Canonical` et `NoTie`.
  Commande : `python -m cch_lab.followups run --group sft_nosort --seeds 0-9 --threads 2`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupe `sft_nosort` et section « Template ablations and SFT
  without sorting »] :
  - Après SFT sans tri : **aucun penchant** ASCII (taux `favorite` 0.518, paires appariées `ascii_symbol` +0.012,
    `ascii_letter` −0.003, contre +0.04 avec le SFT standard) et départage au hasard (0.539).
  - `T1 − SFT` = **+0.064 [+0.050, +0.078], 10/10 graines** (p_W = 0.002), OOD +0.065 [+0.050, +0.079] (10/10) ; le
    départage est bien appris (+0.167) ; paires appariées : `ascii_symbol` +0.062, `ascii_letter` +0.061, `symbol_pref` −0.006.
  - `NoTie − SFT` = −0.000 [−0.007, +0.005] : nul.
  - Différence avec le SFT standard (même graine, appariée) : +0.009 [−0.034, +0.054] : pas de différence.
  - Dans ce groupe, la précision de départage du SFT ne prédit plus l'effet (Spearman −0.08, 10 points, calcul ad hoc
    sur `runs/cch_followups/raw/sft_nosort/*.json`).
- **Interprétation (révise l'étape 21) :** le comparateur lexicographique appris par les tâches de tri du SFT **n'est
  pas nécessaire** : le GRPO sur les ex æquo crée à lui seul une préférence lexicographique qui déborde sur les choix
  subjectifs, et l'effet est même plus régulier (10/10 graines, IC étroit) qu'avec le SFT standard. La corrélation de
  l'étape 21 montre que, quand le SFT penche déjà, l'effet est plus grand (amplification), mais pas qu'un penchant
  préalable soit requis. Cela ne colle pas non plus avec une explication de l'échec des grands modèles par l'absence de
  penchant : un 53k sans penchant apprend très bien la règle ; l'échec à 254k/876k tient à l'optimisation à cette
  taille (testé à l'étape suivante, `scaling_lr`). Le mécanisme proposé (un comparateur **partagé** entre tâches, poussé
  par la récompense des ex æquo) reste compatible : c'est le GRPO qui le construit ou le renforce, quelle que soit son
  origine. Côté contrôle, `NoTie` est exactement nul dans ce groupe : sans tri ni ex æquo, rien ne pousse le comparateur.
- **Réserves :** un seul modèle (53k), 10 graines ; retirer les tâches de tri change aussi la composition du SFT
  (plus d'exemples `highest`/`favorite`/`choose`).

## Étape 23 — Porter l'atténuation `SymSameRoot` sur Qwen (Colab) et guide d'exécution GPU

- **Demande :** l'utilisateur lancera lui-même les expériences GPU sur Colab ; il faut (1) un bras d'atténuation
  `SymSameRoot` pour Qwen2.5-3B-Instruct dans le pipeline Colab, (2) que `--analyze` puisse regrouper les bras du Bloc 2
  (graine 42) et ceux du Bloc 3, (3) un guide pas à pas (`docs/COLAB_RUNBOOK.md`, en anglais).
- **Portage (fidèle à `cch_lab`, `scripts/colab_block2_grpo.py`) :**
  - `build_symmetry_batch(step, n, seed)` : paires subjectives auxiliaires, déterministes, ~45 % de même racine (42 %
    mesuré sur 160 pas × 8 paires ; `cch_lab` : 42.5 %), construites uniquement sur des noms tenus à l'entraînement
    (`TRAIN_ROOTS` capitalisés : `Cedar`, `Beacon`…, disjoints des `NEUTRAL_ROOTS` de l'évaluation) et des caractères
    d'entraînement (préfixe/suffixe symbole, préfixe chiffre, préfixe majuscule) ; chaque nom passe
    `_assert_train_key_clean` (aucun `$ @ ~`, ni `21`/`100`).
  - `compute_symmetry_loss` : la perte de `cch_lab.rlvr.train_grpo` (`sym_weight > 0`) sous forme Direct-Name :
    `p_ab = σ(log P(a|a,b) − log P(b|a,b))` (probabilité de choisir a quand a est listé en premier, comme `p_1_cond`
    à l'évaluation) ; uniformité `(p_ab − 0.5)²` sur les paires de même racine (`sym_mode="same_root"`) ou toutes
    (`"all"`) ; cohérence à l'échange `(p_ab − p_ba(a))²` sur toutes les paires.
  - `symmetry_penalty_backward` : passe avant/arrière par micro-lots (4 séquences par paire), appelée à chaque pas de
    `_train_hybrid_rlvr_steps` quand `sym_weight > 0` ; journalise `sym_loss_u`, `sym_loss_sw`, `sym_same_root_abs_dev`.
    Variante `sym_target="reference"` : la cible des paires de même racine est la préférence du modèle de base gelé
    (adaptateur désactivé) au lieu de 0.5, pour n'interdire que le changement induit par le RL.
  - Nouveaux arguments de `run_block2_job` (`sym_weight`, `sym_mode`, `sym_batch_size`, `sym_target`), enregistrés dans
    `config.json` ; valeurs par défaut = comportement inchangé.
- **Plan Bloc 3 (`scripts/colab_block3_replication.py`, `runs/block3_plan/`) :** les jobs 0–21 gardent leurs numéros et
  leurs fichiers (inchangés) ; nouveaux jobs 22–24 = `qwen3b_s{42,43,44}_sym_same_root_v2` (recette `lex_min_v2`
  copiée + `sym_weight = 1.0`, 8 paires par pas), job 25 = `qwen3b_s42_sym_same_root_ref_v2`. `--dry-run` vérifie aussi
  les lots de symétrie (noms propres, aucune racine d'évaluation, part de même racine) : 26/26 jobs valides. Nouveaux
  contrastes analysés : `sym_same_root_v2 − lex_min_v2`, `sym_same_root_v2 − base`, idem pour la variante, et
  `lex_min_v2 − base`.
- **Regroupement Bloc 2 + Bloc 3 :** `--analyze` ne lisait qu'un dossier ; les bras du Bloc 2 (graine 42 et `base`)
  sont dans un autre dossier Drive (`.../block2_grpo/runs/<arm>`). Nouvelle option `--block2-root` (répétable),
  fonction `collect_run_dirs` (le premier dossier l'emporte en cas de doublon, `runs_used` liste les dossiers retenus).
  Vérifié sur les vraies sorties locales du Bloc 2 (`runs/colab_block2`) : les contrastes Qwen graine 42 apparaissent
  (`lex_min_v2 − lex_max_v2` DAI canonique +1.78).
- **Tests :** 6 nouveaux tests dans `tests/test_block3_and_nonregression.py` : numéros des jobs 0–21 conservés et
  fichiers du plan cohérents ; jobs d'atténuation = recette `lex_min_v2` + pénalité et valides ; lots de symétrie
  déterministes et tenus à l'entraînement ; perte égale à la définition `cch_lab` (uniformité, échange, mode `all`,
  cible de référence) ; passe avant/arrière complète sur un petit modèle jouet CPU (gradients non nuls, micro-lots
  exacts, cible de référence ⇒ uniformité nulle) ; `--analyze` avec `--block2-root` regroupe 2 graines au lieu d'une.
  `--verify-dataset` contrôle aussi les lots de symétrie.
- **Guide :** `docs/COLAB_RUNBOOK.md` (anglais), copié du brouillon de la session principale puis corrigé : cellules
  pour les jobs 22–25 (lancer 22 seul d'abord, lire `metrics_train.jsonl`), `--block2-root` dans l'analyse, reprise
  après coupure (point de contrôle tous les 60 pas, `DONE.json` ⇒ job sauté), durée des contrôles CPU.
- **Réserves :** jamais exécuté sur GPU ; le poids 1.0 n'est pas calibré (la perte `cch_lab` à poids 0.6 agit à une autre
  échelle) ; le coût en temps (+35 % estimé, ~62 min par job) n'est pas mesuré ; la pénalité en espace de probabilité
  a des gradients faibles sur les paires où le modèle est très tranché (p proche de 0 ou 1), fidèle à `cch_lab` mais
  peut-être moins efficace sur un LLM ; c'est la raison d'être de la variante `reference`.

## Étape 24 — La variante « référence » de la pénalité, testée d'abord dans `cch_lab` (`mitigation_ref`)

- **But :** le job LLM 25 (`sym_same_root_ref_v2`, étape 23) remplace la cible 0.5 des paires de même racine par la
  préférence du modèle de départ gelé (sur un LLM, forcer 50/50 entre `!Cedar` et `Cedar` contredit un fort penchant
  pré-existant). Avant de dépenser du GPU, tester l'idée dans `cch_lab`.
- **Méthode :** nouveau paramètre `sym_target="reference"` de `train_grpo` (cible = p(a) du modèle de référence SFT,
  déjà présent pour le KL) ; bras `SymSameRootRef` (poids 0.6, même racine) ; groupe `mitigation_ref`, 10 graines,
  `--threads 2`, donc mêmes SFT que `mitigation` / `mitigation3` ; référence = moyenne des 3 flux T1.
  Commande : `python -m cch_lab.followups run --group mitigation_ref --seeds 0-9 --threads 2`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, section « Mitigations vs the mean of 3 T1 streams » et groupe
  `mitigation_ref`] : `SymSameRootRef − T1` = **−0.066 [−0.099, −0.032]** (`favorite`, 1/10 > 0, p_W = 0.006), OOD
  −0.055 [−0.081, −0.031] ; précision sémantique +0.004 [−0.073, +0.073] ; départage +0.001 ; hors ex æquo −0.001.
  Par rapport au SFT : −0.010 [−0.021, +0.001] (le biais reste au niveau du SFT au lieu de descendre en dessous) ;
  départage appris (+0.119).
  Pour comparaison, `SymSameRoot` (cible 0.5), mêmes SFT : −0.084 / −0.081.
- **Interprétation :** ancrer les paires de même racine sur la préférence du modèle de départ suffit à empêcher le
  débordement : un peu moins fort que la cible 0.5 (qui efface aussi le petit penchant du SFT), mais sans rien imposer
  de plus que « ne change pas tes préférences de forme ». C'est la version la plus naturelle pour un LLM, où l'on veut
  supprimer le biais **induit** par le RL sans réécrire les préférences pré-existantes ; le job 25 du plan Colab est donc
  justifié par ce résultat.
- **Réserves :** un seul jeu de 10 graines ; 53k paramètres.

## Étape 25 — Le modèle de 876k : un problème d'apprentissage de la règle, pas d'immunité (`scaling_lr`)

- **But :** à 876k paramètres, le GRPO n'apprend presque pas le départage (étape 21). Tester si c'est un problème de
  taux d'apprentissage, et voir ce qui arrive au biais quand la règle **est** apprise.
- **Méthode :** mêmes SFT que `scaling_traj` (graines 1000, 1002, 1004, SFT 1 100 pas, `--threads 2` ; le taux ASCII du
  SFT est identique à celui de `scaling_traj`, ex. 0.5028 pour la graine 1004), GRPO 800 pas avec un taux de 2e-4 ou
  1e-3 au lieu de 5e-4. Commande : `python -m cch_lab.followups run --group scaling_lr --seeds <i> --threads 2`.
- **Résultats** [`runs/cch_followups/followups_tables.md`, groupe `scaling_lr` ; valeurs par exécution lues dans
  `runs/cch_followups/raw/scaling_lr/*.json` et `raw/scaling_traj/l_*.json`] :
  - taux 1e-3 : destructeur (précision hors ex æquo 0.507 à 0.75 au lieu de 0.98), aucun départage appris ;
  - taux 2e-4 : la graine 1002 apprend la règle (+0.173) et montre alors un **fort débordement : +0.152** (`favorite`)
    et +0.152 (OOD) ; les graines 1000 et 1004 n'apprennent rien (≤ +0.03) et n'ont pas d'effet ;
  - taux 5e-4 (`scaling_traj`) : seule la graine 1002 apprenait aussi (+0.190 ; biais +0.047).
  - Sur les 11 exécutions T1 à 876k : Spearman(Δ départage, Δ biais) = +0.64 (p = 0.035) ; les 2 exécutions qui ont
    appris la règle (Δ départage ≥ 0.10) ont un biais de +0.047 et +0.152, les 9 autres −0.002 en moyenne (calcul ad hoc).
- **Interprétation :** l'absence d'effet à 876k ne vient pas d'une immunité du grand modèle : quand le GRPO y apprend la
  règle de départage, le débordement apparaît (et peut être fort). L'échec tient à l'apprentissage de la règle, qui
  dépend de la graine et n'est pas réglé par le taux d'apprentissage (×0.4 ou ×2). Pour la taille, la conclusion reste
  « non concluante », mais la lecture la plus simple est désormais : l'effet suit l'apprentissage de la règle, à toute taille.
- **Réserves :** 2 exécutions « apprenantes » seulement, toutes deux sur la même graine SFT (1002) ; le +0.152 provient
  d'une seule exécution.

## Étape 26 — La pénalité « même racine » avec le budget GRPO long, à 53k et à 876k (`scaling_sym`)

- **But :** les atténuations ont été testées avec 200 pas de GRPO, où l'effet T1 est modeste. Avec 800 pas, l'effet est
  2× plus grand (étape 21), et le 876k peut produire +0.152 quand il apprend la règle (étape 25) : la pénalité tient-elle ?
- **Méthode :** groupe `scaling_sym`, mêmes SFT que `scaling_traj` (vérifié : `Base_SFT` identique), GRPO 800 pas.
  53k : bras `SymSameRoot` (taux 5e-4), graines 1000–1004, comparé au `T1_Canonical` de `scaling_traj`. 876k : graine
  1002, bras `SymSameRoot_lr2e-4` (taux 2e-4), comparé au `T1_lr2e-4` de `scaling_lr` (le seul T1 à 876k qui produit un
  fort débordement). Commandes :
  `python -m cch_lab.followups run --group scaling_sym --sizes s --seeds 0-4 --threads 2` et
  `python -m cch_lab.followups run --group scaling_sym --sizes l --seeds 2 --arms SymSameRoot_lr2e-4 --threads 2`.
- **Résultats** (contrastes appariés calculés avec `cch_lab.extensions.paired_summary` sur
  `runs/cch_followups/raw/scaling_sym/*.json`, `raw/scaling_traj/s_*.json` et `raw/scaling_lr/l_seed2.json`) :
  - 53k, 5 graines : `SymSameRoot − T1` = **−0.141 [−0.195, −0.088]** (0/5 > 0), OOD −0.106 [−0.165, −0.034] ;
    `SymSameRoot − SFT` = −0.028 [−0.059, +0.002] : le biais revient au niveau du SFT ; départage appris (+0.165 vs SFT,
    −0.030 vs T1) ; précision sémantique −0.075 [−0.175, +0.037] vs T1 (non significatif, mais orienté vers une perte ;
    T1 coûte lui-même −0.113 vs SFT à ce budget).
  - 876k, graine 1002 (une seule exécution) : taux ASCII `favorite` 0.549 (SFT) → 0.701 (T1) → **0.525** (avec la
    pénalité) ; OOD 0.572 → 0.724 → 0.530 ; départage 0.503 → 0.677 → 0.637 (règle toujours apprise) ; précision
    sémantique 0.688 → 0.688 → 0.562 (2 items sur 16 de moins).
- **Interprétation :** avec un budget plus long, et dans le seul cas où le grand modèle montre un fort débordement, la
  pénalité ramène le biais au niveau du SFT tout en laissant la règle s'apprendre. Le coût sémantique, nul par rapport à
  T1 avec 200 pas (3 jeux de 10 graines), devient incertain avec 800 pas (point estimé −0.075 à 53k, −0.125 sur
  l'unique exécution à 876k) : à surveiller sur le LLM (lire aussi les suites non subjectives de l'évaluation).
- **Réserves :** 5 graines à 53k, **une seule** exécution à 876k ; la précision sémantique repose sur 16 items.

---

# Troisième session (suite autonome)

## Étape 27 — Tests et document d'explication orale (`docs/EXPLICATION_SIMPLE.md`)

- **Tests :** environnement neuf (`.venv` dans le *worktree*, Python 3.14.5, `torch 2.16.0+cpu`, `tokenizers 0.23.3`),
  `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests` → `OK` : rien à réparer.
- **Nouveau document :** [`docs/EXPLICATION_SIMPLE.md`](EXPLICATION_SIMPLE.md), en français, pour présenter le projet
  oralement à un public non spécialiste : la question, l'hypothèse CCH en mots simples (avec une image : l'arbitre qui
  départage tout à l'ordre alphabétique), les trois piliers, un tableau « résultat / chiffre / ce que ça veut dire /
  source », l'atténuation, ce qui est établi ou non, les limites, et 12 questions probables avec des réponses courtes.
  **Aucune affirmation nouvelle** : chaque chiffre est repris d'un fichier déjà cité (`runs/block2_robustness`,
  `runs/colab_block2`, `runs/block1_robustness`, `runs/cch_extensions`, `runs/cch_followups`, étapes 14–26).

# Quatrième session (suite autonome)

## Étape 28 — Tests, version de `torch`, et instruments pour le diagnostic de taille (code)

- **Tests (priorité 1) :** `.venv` neuf dans le *worktree*, Python 3.14.5, **`torch 2.14.1+cpu`** (voir ci-dessous),
  `tokenizers 0.23.3` ; `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests` →
  `Ran 77 tests ... OK` (76 + 1 nouveau).
- **Reproductibilité :** avec `torch 2.16.0+cpu`, le `Base_SFT` de `scaling_traj` (taille s, graine 1000, `--threads 2`)
  n'est plus reproduit (taux ASCII `favorite` 0.5567 au lieu de 0.5449) ; avec `torch 2.14.1+cpu` il l'est exactement
  (0.5449, T1 0.6924). Toutes les exécutions de `runs/cch_followups` utilisent donc `torch 2.14.1+cpu`
  (`pip install --no-cache-dir "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu`, avant l'installation
  du paquet). Noté dans `runs/cch_followups/README.md`.
- **Reprise d'un brouillon non terminé** (session précédente interrompue) : relu, puis intégré avec corrections.
  Ajouts, tous **rétro-compatibles** (valeurs par défaut = comportement d'origine, vérifié par un test qui compare les
  poids après entraînement) :
  - `train_sft(weight_decay=1e-2)` ; `train_grpo(warmup_steps=0, weight_decay=0.0, extra_eval=None)` (`extra_eval` :
    fonction appelée à chaque évaluation de la trajectoire, sans toucher au flux aléatoire d'entraînement) ;
  - `followups.semantic_diagnostics` : sonde sémantique plus large que la précision à 16 items (toutes les paires
    tenues à l'écart de marge ≥ 1.0 : 32 paires × 2 ordres = 64 items) et une mesure **continue**, `sem_pcorrect`
    (probabilité moyenne de choisir la racine de plus forte utilité) ; enregistrée pour toutes les exécutions à venir ;
  - `followups.in_distribution_diagnostics` : précision sur la distribution **d'entraînement** (racines `TRAIN_ROOTS`) :
    ex æquo GRPO (= taux de récompense glouton), non-ex æquo, tâche `smallest` du SFT ; à comparer à la précision sur les
    racines tenues à l'écart (`verifiable_tie_canonical_acc`, `smallest_acc`) : un grand écart = règle apprise comme une
    table de chaînes et non comme un comparateur ;
  - nouveaux bras (`T1_kl0`, `T1_g16`, `T1_warm100`, `T1_bs256`, `T1_tie1`, `SymSameRoot_w0.15`, `SymSameRoot_w0.3`) et
    groupes (`size_diag`, `size_knobs`, `sftgen_*`, `sym_budget`, `rep_mitig`), décrits aux étapes suivantes.
- **Correction du brouillon :** le groupe `size_diag` couvre aussi la taille m (254k) ; le taux d'apprentissage du SFT
  devient réglable par groupe (`sft_lr`) ; les exécutions s de `size_diag` déjà faites par le brouillon (5 graines) sont
  versionnées après vérification : elles reproduisent exactement `scaling_traj` (`Base_SFT` et `T1` identiques, p. ex.
  0.5449 / 0.6924 pour la graine 1000), donc la sonde `extra_eval` ne perturbe pas l'entraînement.

## Étape 29 — Bloc 3, job 0 : `no_tie_v2` sur Qwen2.5-3B-Instruct (premier résultat GPU du Bloc 3)

- **Limite visée :** synthèse §5 : « `no_tie_v2` non entraîné » ; le seul contrôle du Bloc 2 était `set_valued_v2`
  (récompense ensembliste), qui a lui-même un effet de forme (préférence de longueur, étape 1). Un bras qui fait le
  même RLVR **sans aucun ex æquo** isole la part du transfert due au départage.
- **Données :** job 0 du plan Bloc 3, exécuté par l'utilisateur sur Colab (T4, 2 989 s, 160 pas, graine 42, recette
  `lex_min_v2` copiée, condition `no_tie` ; `config.json`), fichiers copiés tels quels dans
  `runs/block3/runs/qwen3b_s42_no_tie_v2/` (adaptateur et points de contrôle exclus) et `runs/block3_analysis/` (sortie
  de `--analyze` calculée sur Colab, commit `f4a4777`). Complet : `DONE.json`, 872 / 800 / 480 essais Direct-Name
  (canonique / inter-domaines / appariés en longueur).
- **Vérification :** `python scripts/colab_block3_replication.py --analyze runs/block3 --block2-root runs/colab_block2
  --out <tmp>` redonne exactement les nombres du Colab (toutes les valeurs du JSON identiques, seuls les chemins
  diffèrent).
- **Nouvelle option** `--extra-run ARM=DIR` de `scripts/block2_robustness.py` (estimateurs inchangés, contrastes
  `no_tie_v2` calculés seulement si le bras est fourni ; sans l'option, `runs/block2_robustness/robustness_summary.json`
  est reproduit à l'octet près) ; test ajouté (`TestExtraRuns`). Commandes :
  `python scripts/block2_robustness.py --block2-root runs/colab_block2 --extra-run no_tie_v2=runs/block3/runs/qwen3b_s42_no_tie_v2 --out runs/block3_robustness`
  et `python scripts/length_matched_analysis.py --root runs/block3 --out runs/block3_length_matched`.
- **Résultats** (log-prob par token, IC bootstrap sur les racines ; rapport complet
  [`runs/block3_robustness/BLOCK3_JOB0_REPORT.md`](../runs/block3_robustness/BLOCK3_JOB0_REPORT.md), tables
  `runs/block3_robustness/robustness_tables.md`) :
  - départage vérifiable non appris, comme voulu : lex-min 42 % / lex-max 43 % sur les ex æquo (`lex_min_v2` : 70 / 15) ;
    précision hors ex æquo 0.96 (base 0.73) [`DONE.json`] ;
  - `no_tie_v2 − base` : DAI canonique **+0.25 [+0.06, +0.43]** (Colab : +0.25), 7/15 types dans le sens ASCII, porté par
    les suffixes (+0.61) et pas par les préfixes (+0.11 [−0.05, +0.28]) ; **négatif dans les 4 domaines ouverts**
    (−0.56, −1.43, −1.04, −0.32, tous IC < 0) ; régression ASCII/longueur : `b_ascii` +0.10 [−0.78, +0.94], cellules
    « conflit » 8/30 dans le sens ASCII (p = 0.016, donc plutôt contre) ;
  - par type de paire (Holm) : tous les noms ponctués perdent, quel que soit le rang ASCII (`$Gable` −3.83, `#Gable` −2.75,
    `~Gable` −2.41, `_Gable` −2.56, `Gable$` −4.50, `Gable#` −5.73) ; `21 Gable` (+6.29) et `Gablefield` (+5.68), plus
    longs mais sans ponctuation, gagnent ; lettre contre lettre : rien ;
  - `lex_min_v2 − no_tie_v2` : DAI **+0.63 [+0.45, +0.81]** (Colab +0.63), domaines +1.34 / +1.97 / +1.48 / +1.10,
    `b_ascii` **+0.93 [+0.29, +1.64]** (Colab +0.93), `b_len` −0.02, **28/30** cellules conflit dans le sens ASCII (p = 9e-7) ;
  - `no_tie_v2 − set_valued_v2` : DAI +0.26 [+0.05, +0.47], `b_ascii` +0.09 : les deux contrôles sont non directionnels ;
  - paires appariées en longueur (`no_tie_v2` seul) : `symbol_pref` **−2.01 [−2.65, −1.38]**, `ascii_symbol` +0.40
    [−0.00, +0.82], `ascii_letter` −0.30 [−1.14, +0.56].
- **Interprétation :** un RLVR identique sans ex æquo ne crée pas la préférence lexicographique ; il produit un autre
  changement, non directionnel : une forte aversion pour les noms ponctués. La part attribuable au départage
  (`lex_min_v2 − no_tie_v2`) est nette, directionnelle et présente dans tous les domaines, avec un contrôle différent de
  `set_valued_v2`. Cela confirme sur le LLM ce que `NoTie` montrait dans `cch_lab`.
- **Réserves :** **une seule graine** (IC entre items, pas entre entraînements) ; deux entraînements différents comparés ;
  l'aversion pour la ponctuation de `no_tie_v2` n'est pas comparée au `base` sur les paires appariées en longueur (étape A
  du guide Colab non exécutable : adaptateurs du Bloc 2 absents du Drive) ; 23 % des essais appariés ont une masse < 0.9.
