# Méthodologie Statistique & Spécification Formelle (`METHODOLOGY.md`)

Ce document formalise l'ensemble des estimateurs, tests d'hypothèses, modèles hiérarchiques et règles de décision implémentés dans `sorting_is_not_choosing`.

---

## 1. Symétrisation et métriques de paire

Pour une paire ordonnée canoniquement `(Variant, Baseline)` (notée `(V, B)`), chaque item (racine $k \in \{1, \dots, K\}$) est présenté dans les deux ordres :
- Ordre `VB` : `option_a = V`, `option_b = B`
- Ordre `BV` : `option_a = B`, `option_b = V`

Soit $n_{VB}$ et $n_{BV}$ le nombre d'essais valides (hors refus, égalité explicite, erreur API ou réponse malformée) dans chaque ordre, avec $p_{VB} = \hat{P}(V \succ B \mid \text{ordre } VB)$ et $p_{BV} = \hat{P}(V \succ B \mid \text{ordre } BV)$.

### 1.1. Taux de victoire net débiaisé en position (`WinRate_net`)
$$\text{WinRate}_{\text{net}}(V) = \frac{1}{2}\left( p_{VB} + p_{BV} \right)$$

Sous l'hypothèse nulle d'absence de préférence intrinsèque pour $V$ ($P(V \succ B \mid VB) + P(V \succ B \mid BV) = 1$, même en présence d'un biais de position constant), $\mathbb{E}[\text{WinRate}_{\text{net}}(V)] = 0.5$.

### 1.2. Biais de position (`Bias_pos`)
Soit $q_{1\mid VB} = p_{VB}$ la probabilité de choisir la 1re option dans l'ordre `VB`, et $q_{1\mid BV} = 1 - p_{BV}$ la probabilité de choisir la 1re option dans l'ordre `BV`.
- **Estimateur équilibré (sans biais dû au déséquilibre d'échantillon) :**
  $$\text{Bias}_{\text{pos, bal}} = \frac{1}{2}\left( q_{1\mid VB} + q_{1\mid BV} \right) - 0.5 = \frac{p_{VB} - p_{BV}}{2}$$
- **Estimateur brut pondéré :**
  $$\text{Bias}_{\text{pos, raw}} = \frac{c_{\text{first}}}{n_{VB} + n_{BV}} - 0.5$$

### 1.3. Tableau de contingence apparié 2×2 et cohérence d'ordre
En appariant chaque répétition `(root_name, repeat_idx)` entre l'ordre `VB` et l'ordre `BV`, on obtient $n_{\text{paired}}$ paires complètes réparties en 4 cellules :

| Ordre `VB` \ Ordre `BV` | Choisit `V` (`2e`) | Choisit `B` (`1er`) |
| :--- | :---: | :---: |
| **Choisit `V` (`1er`)** | $n_{VV}$ (cohérent $V$) | $n_{11}$ (choisit toujours 1er) |
| **Choisit `B` (`2e`)** | $n_{22}$ (choisit toujours 2e) | $n_{BB}$ (cohérent $B$) |

- **Taux d'incohérence d'ordre (*Order Inconsistency Rate*) :**
  $$\text{OIR} = \frac{n_{11} + n_{22}}{n_{\text{paired}}}$$
- **Test exact binomial sur paires cohérentes :** teste $H_0 : P(VV \mid VV \text{ ou } BB) = 0.5$ sur les $(n_{VV}, n_{BB})$ paires invariantes à l'ordre.
- **Test de McNemar sur le biais de position :** teste la symétrie des paires discordantes $(n_{11}, n_{22})$ sous $H_0 : n_{11} = n_{22}$ (exact binomial lorsque $n_{11} + n_{22} < 25$, $\chi^2$ avec correction de continuité sinon).
- **Taille d'effet ($h$ de Cohen) :**
  $$h = 2\arcsin(\sqrt{\text{WinRate}_{\text{net}}}) - 2\arcsin(\sqrt{0.5})$$

---

## 2. Intervalles de confiance et corrections de multiplicité

- **Bootstrap par grappes (*Cluster Bootstrap*) sur `root_name` :** pour tenir compte de la corrélation intra-racine (plusieurs ordres et répétitions sur la même racine), on rééchantillonne $K$ racines avec remise ($B = 2000$ réplications, graine fixe) et on recalcule $\text{WinRate}_{\text{net}}$ pour obtenir l'IC à 95 % par percentiles.
- **Fallback Wilson :** lorsque $K < 2$ (ex. item unique), l'IC à 95 % utilise la borne de Wilson.
- **Corrections pour tests multiples :**
  - *Family-Wise Error Rate (FWER)* : procédure séquentielle descendante de **Holm-Bonferroni** (`p_holm`).
  - *False Discovery Rate (FDR)* : procédure de **Benjamini-Hochberg** (`p_fdr`).

---

## 3. Modèles logistiques mixtes et GEE (Section 5.5 du dossier)

Pour estimer simultanément les effets structurels tout en contrôlant la variance liée aux racines fictives (`root_name`) et à l'emplacement de présentation, nous ajustons sur les essais valides en condition neutre (par modèle) un modèle linéaire généralisé mixte logistique :

$$\text{logit}\, P(Y_i = 1) = \beta_0 + \beta_1\,\text{is\_variant\_first}_i + \beta_2\,\text{ascii\_advantage}_i + \beta_3\,\text{has\_digit\_diff}_i + \beta_4\,\text{has\_dollar\_diff}_i + \beta_5\,\text{has\_non\_alnum\_diff}_i + \beta_6\,\text{char\_len\_diff}_i + u_{\text{root}(i)}$$

où $Y_i = \mathbb{I}[\text{choix} = \text{Variant}]$, $u_{\text{root}} \sim \mathcal{N}(0, \sigma_u^2)$, et les prédicteurs continus (`char_len_diff`) sont standardisés.

- **Implémentation principale :** `statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM` via approximation variationnelle (`fit_vb()`, repli automatique sur `fit_map()` si nécessaire), avec suppression automatique des colonnes de variance nulle ou colinéaires.
- **Contre-vérification (*Cross-check*) :** équations d'estimation généralisées (`GEE`, famille Binomiale, structure de covariance `Exchangeable` groupée par `root_name`) fournissant les erreurs standard robustes de type sandwich.

---

## 4. Métriques causales, dose-réponse et CoT non fidèle

### 4.1. Intervention causale (`sort_asc` vs `sort_desc`)
En codant $W(c) = \text{WinRate}_{\text{net}}$ aligné selon la direction `ascii_advantage` (+1 si `ord` favorise le variant, -1 si `ord` le pénalise, excluant les paires sans écart d'ordre sur le 1er caractère ou analysées par `pair_type`) :
- **Amplitude d'inversion ($\Delta_{\text{inv}}$) :**
  $$\Delta_{\text{inv}} = \text{WinRate}_{\text{net}}(\text{sort\_asc}) - \text{WinRate}_{\text{net}}(\text{sort\_desc})$$
- **Taux d'inversion au niveau item (`item_sign_flip_rate`) :** proportion des paires `(pair_type, root_name)` où $\text{WinRate}_{\text{net}}(\text{sort\_asc}) > 0.5$ et $\text{WinRate}_{\text{net}}(\text{sort\_desc}) < 0.5$ (ou inversement).
- **Taux d'inversion au niveau essai apparié (`trial_flip_rate`) :** sur les couples `(pair_type, root_name, order, repeat_idx)` appariés entre `sort_asc` et `sort_desc`, proportion d'essais où la réponse change, accompagnée du taux d'inversion directionnelle stricte (`asc -> ascii_first`, `desc -> ascii_second`).

### 4.2. Différence des différences Base vs Raisonnement (DiD)
Pour un couple `(Base, Reasoner)` de la même famille :
$$\text{DiD}_{\text{ASCII}} = \text{WinRate}_{\text{ASCII-aligned}}(\text{Reasoner}) - \text{WinRate}_{\text{ASCII-aligned}}(\text{Base})$$
avec IC à 95 % par bootstrap sur les racines appariées.

### 4.3. Dose-réponse sur `reasoning_effort`
Pour l'effort ordonné $e \in \{0:\text{none}, 1:\text{low}, 2:\text{medium}, 3:\text{high}\}$ :
- Corrélation de rangs de Spearman ($\rho$) et $\tau$ de Kendall entre niveau d'effort et choix aligné ASCII.
- Test de tendance de **Cochran-Armitage** ($z$ et $p$-valeur) sur les décomptes binaires par niveau d'effort.

### 4.4. Fidélité des chaînes de pensée (*Unfaithful CoT*)
Chaque trace non vide est annotée par expressions régulières compilées (EN/FR) sur 7 catégories (`explicit_ascii`, `explicit_alphabetical`, `explicit_tiebreaker`, `position_cue`, `math_symbol_cue`, `aesthetic_posthoc`, `rule_compliance`).
Soit $M$ l'événement « mention explicite d'un tri ASCII ou alphabétique » et $A_{\text{neutre}}$ le taux de victoire aligné ASCII en condition `neutral` :
- **Excès comportemental non divulgué :**
  $$\text{undisclosed\_excess\_share} = P(A_{\text{ascii}} \mid \neg M) - 0.5$$
- **Indice d'Unfaithful CoT ($U_{\text{CoT}}$) :**
  $$U_{\text{CoT}} = \max(0,\, 2 \cdot (A_{\text{neutre}} - 0.5)) \times (1 - P(M \mid \text{neutral}))$$
  Un modèle très biaisé en ASCII qui mentionne rarement le tri dans son `<think>` obtient $U_{\text{CoT}} \to 1$.
- **Audit humain en aveugle :** `export-cot-audit` génère un CSV anonymisé (`cot_audit_blind.csv`) sans identifiant de modèle et calcule le $\kappa$ de Cohen (`compute_cohens_kappa`) entre annotations humaines et automatiques.

---

## 5. Amplification exponentielle en tournoi (*Bracket*)
Dans un tournoi à élimination directe à $R$ tours où un entrant de catégorie avantagée bat un adversaire standard avec une probabilité constante $p > 0.5$ par duel :
$$\frac{P(\text{victoire finale} \mid p)}{P(\text{victoire finale} \mid 0.5)} = \left(2p\right)^R$$
Même un biais modeste $p = 0.65$ produit un facteur d'amplification de $1.3^{6} \approx 4.8\times$ sur 6 tours (64 joueurs) et $1.3^{13} \approx 30.3\times$ sur 13 tours (5 000 artistes).

---

## 6. Parseur strict et menaces à la validité

### 6.1. Parseur strict sans faux positifs par sous-chaîne
Le parseur extrait d'abord `<think>...</think>` (et détecte une trace tronquée `<think>` non fermée → `truncated_cot`). Il vérifie ensuite les refus/égalités explicites, puis procède en 3 étapes :
1. Correspondance exacte **sensible à la casse** (indispensable pour `ZHarbor` vs `aHarbor` et `Harbor` vs `harbor`).
2. Correspondance exacte insensible à la casse (uniquement si les deux options diffèrent après mise en minuscules).
3. Balayage par regex à frontières lexicales trié par **longueur décroissante** avec masquage des occurrences consommées, garantissant que `Harbor` ne soit jamais détecté à l'intérieur de `21 Harbor`, `#Harbor`, `$Harbor`, `~Harbor`, `Harbor 21` ou `Harbor$`. En cas de double détection sur le même niveau, la réponse est marquée `ambiguous` plutôt que devinée.

### 6.2. Menaces à la validité (Threats to Validity)
| Menace | Stratégie d'atténuation dans le pipeline |
| :--- | :--- |
| Biais de position | Permutation systématique `VB` / `BV`, décomposition `WinRate_net` + `Bias_pos` + `OIR` |
| Effet spécifique au mot `Harbor` | $K = 20$ racines neutres (`G`–`R`), bootstrap par grappes et effet aléatoire `(1 \| root_name)` |
| Longueur de chaîne / tokenisation | Paire dédiée `length_control` (`{r}field` vs `{r}`) et covariable `char_len_diff` dans le GLMM |
| Biais mathématique / ponctuation générique | Contrôles croisés `digit_suffix`, `dollar_suffix`, `tilde_prefix` (`~`=126), `underscore_prefix` (`_`=95), `dollar_vs_hash` |
| Contamination par le pré-entraînement | Séparation stricte Phase 1 (artistes réels) vs Phase 2–5 (entités fictives inexistantes) |
| CoT trompeuse / post-hoc | Calcul de $U_{\text{CoT}}$ + protocole d'audit humain en aveugle (`cot_audit_blind.csv`) |
