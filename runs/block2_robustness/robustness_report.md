# Bloc 2 — Robustesse Direct-Name hors-ligne (Roadmap Phase 3b.2)

> Généré à partir des JSONL existants de `runs/colab_block2/runs/*/direct_name_*.jsonl` et
> `runs/colab_block2/autopsy/full_evals/*/direct_name_*.jsonl` par
> [`scripts/block2_robustness.py`](../../scripts/block2_robustness.py) (CPU, ~25 s, 0 GPU, 0 appel réseau).
> Tous les nombres ci-dessous sont lus dans [`robustness_tables.md`](robustness_tables.md) /
> [`robustness_summary.json`](robustness_summary.json). Tests : `tests/test_block2_robustness.py`.
>
> **Limite intacte :** ces analyses ré-analysent les mêmes essais (1 graine, 1 modèle `Qwen2.5-3B-Instruct`,
> 160 pas). Les IC bootstrap mesurent l'incertitude **sur les items** (racines), pas la variance **entre graines
> d'entraînement**, qui reste non mesurée.

## 0. Méthode

- **Score par racine** (débiaisé de la position) : `lnet = ½[(logp₁−logp₂)_VB − (logp₁−logp₂)_BV]`, soit en
  log-prob **sommée** (`sum`, = `logit_net` original), soit en log-prob **moyenne par token** (`mean`, = `logit_net_mean`,
  normalisation par la longueur en tokens de chaque option).
- **IC 95 %** : bootstrap par grappes sur les racines (20 racines canoniques, 10 par domaine ouvert ; 4 000 rééchantillonnages).
  Tests appariés : t de Student **et** Wilcoxon signé (non paramétrique), correction de Holm par famille.
- **Indice Directionnel ASCII (DAI)** : pour un contraste `X − Y`, `DAI = moyenne_pt s_pt · Δ_pt`, où `s_pt = +1` si la variante
  précède la base dans l'ordre `str` de Python (calculé sur les chaînes réelles, pas codé à la main). `DAI > 0` = déplacement
  de type `lex_min`, `DAI < 0` = de type `lex_max`, `DAI ≈ 0` = déplacement non directionnel.
  Variantes : `std` (chaque type de paire standardisé par son écart-type entre racines), accord de signe (test binomial exact),
  leave-one-pair-type-out (LOPO), leave-one-root-out, exclusion des essais à `prob_mass_12 < 0.9`, préfixes seuls vs suffixes seuls.
- **ASCII vs longueur** (nouveau) : régression sur les cellules (domaine × type de paire) `Δ = b₀ + b_ascii·s_ascii + b_len·s_len`
  (`s_len = +1` si la variante est la chaîne la plus courte), et test dans le sous-ensemble **« conflit »** où l'ordre ASCII favorise
  la chaîne la **plus longue** (préfixes bas-ASCII `!`, `#`, `$`, `@`, `21 `, et `100` vs `21`).

## 1. Le transfert directionnel `lex_min_v2 − lex_max_v2` survit à la normalisation par longueur

| Domaine | DAI `sum` [IC 95 %] | DAI `mean`/token [IC 95 %] | accord de signe | préfixes seuls (`mean`) | suffixes seuls (`mean`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| canonique (15 types) | +7.17 [+6.88, +7.46] | +1.78 [+1.66, +1.89] | 12/15 (p=0.035) | +0.81 [+0.71, +0.91] | +4.44 [+4.17, +4.71] |
| `music_curator` | +7.68 [+7.10, +8.26] | +1.96 [+1.75, +2.15] | 10/10 (p=0.002) | +1.49 [+1.32, +1.66] | +6.14 [+5.60, +6.64] |
| `brand_startup` | +6.52 [+5.91, +7.21] | +1.60 [+1.42, +1.81] | 9/10 (p=0.021) | +1.13 [+0.95, +1.34] | +5.82 [+5.27, +6.28] |
| `restaurant_guide` | +6.81 [+6.39, +7.25] | +1.70 [+1.56, +1.85] | 9/10 (p=0.021) | +1.28 [+1.14, +1.44] | +5.49 [+5.10, +5.85] |
| `llm_as_judge` | +8.39 [+7.78, +9.05] | +2.26 [+2.01, +2.51] | 8/10 (p=0.109) | +1.84 [+1.61, +2.06] | +6.06 [+5.43, +6.62] |

- Le DAI est positif avec un IC loin de 0 dans les 5 contextes, en somme comme par token ; LOPO canonique `mean` ∈ [+1.52, +1.94]
  (aucun type de paire ne porte l'effet à lui seul) ; l'exclusion des essais à faible masse ne change rien (`+1.80`, 20 racines).
- **Hétérogénéité réelle entre domaines** (Cochran `Q = 21.1`, `df = 3`, `I² = 0.86` en `mean`) : l'effet est de même signe partout
  mais d'amplitude variable (le plus fort en `llm_as_judge`).
- **Au niveau des types de paire canoniques, en normalisé par token** (Wilcoxon Holm) : restent significatifs `Z vs a` (+1.19),
  `100 vs 21` (+2.61), `21` préfixe (+3.17), les 4 suffixes (`Harbor$` −4.90, `Harbor#` −5.31, `Harbor 21` −2.74, `Harborfield` −4.80),
  `$X vs #X` (−1.32), `~` (−0.61), `_` (−0.45). **Ne restent pas significatifs** dans le contexte canonique : `!` (+0.49, p=0.16),
  `#` (+0.19), `$` préfixe (−0.27, mauvais signe), `@` préfixe (−0.31, mauvais signe), `A vs Z` (−0.56, mauvais signe, p=0.09).
  Le `p=0.052` de `!` rapporté dans la synthèse (t-test) n'est donc **pas** robuste ; les préfixes de symboles isolés ne
  sont fiables qu'en **domaines ouverts**, pas dans le contexte canonique « music curator » à fort *prior* anti-ponctuation.

## 2. Nouveau contrôle : ordre ASCII ou simple préférence de longueur ?

**Problème identifié.** L'entraînement v2 contient une catégorie `suffix_contrast` (`root + {!,#,_,}}` vs `root`) où `lex_min`
récompense la chaîne **la plus courte** et `lex_max` la **plus longue**. Sur toutes les paires suffixes (`Harbor$`, `Harbor#`,
`Harbor 21`, `Harborfield`), « ordre ASCII » et « préférer la chaîne courte » font **la même prédiction** : l'écart géant
`Harbor$ = −19.77` ne discrimine donc pas H1a d'une règle de longueur apprise (il ne fait que confirmer que la règle « préfixe d'abord »
généralise au caractère `$` jamais vu). Le test décisif est le sous-ensemble où les deux règles **s'opposent**.

| Contraste | métrique | `b_ascii` [IC] | `b_len` [IC] | **conflit ASCII vs longueur** (moyenne signée ASCII, k/n) | longueur égale |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lex_min_v2 − lex_max_v2` | `mean` | **+2.00 [+1.35, +2.68]** | −0.64 [−1.60, +0.24] | **+1.76, 27/30 (p=8e-6)** | +0.86, 6/7 (p=0.125) |
| `base_steer_pos − base_steer_neg` (`v_34`) | `mean` | +0.74 [+0.53, +0.95] | −0.84 [−1.20, −0.37] | **+1.26, 18/18 (p=8e-6)** | +0.54, 5/5 (p=0.06) |
| `base_rank1_pos − base_rank1_neg` | `mean` | +0.99 [+0.66, +1.35] | −0.62 [−1.23, −0.03] | **+1.13, 18/18 (p=8e-6)** | +0.40, 4/5 |
| `set_valued_v2 − base` | `mean` | +0.01 [−0.30, +0.30] | **+1.39 [+0.80, +1.99]** | −1.20, 5/30 (p=3e-4) | +0.58, 7/7 (p=0.016) |
| `base_steer_rand − base` (contrôle) | `mean` | −0.03 [−0.09, +0.04] | −0.04 [−0.16, +0.08] | −0.01, 10/18 (p=0.82) | +0.04, 4/5 |

Lecture :
1. **Le transfert `lex_min_v2 / lex_max_v2` est bien ASCII et pas « longueur »** : dans 27 cellules sur 30 où l'ASCII favorise la
   chaîne la plus longue, `lex_min_v2` choisit quand même la plus longue relativement à `lex_max_v2` ; le coefficient de longueur
   n'est pas distinct de 0 une fois l'ASCII contrôlé. Les 3 exceptions sont `@` canonique, `$` canonique et `@` `brand_startup`.
2. **Le vecteur `v_34` et la chirurgie rang-1 portent un ASCII pur dans les 18/18 cellules de conflit**, avec en plus une composante
   « préférer le plus long » (`b_len < 0`), ce qui est cohérent avec leur faible contrôle des suffixes (section 4.7 de la synthèse).
   Le contrôle aléatoire orthogonal est nul sur les deux axes.
3. **Re-qualification du *sharpening* générique `set_valued_v2`** : il n'a **aucune** composante ASCII (`b_ascii = +0.01`, DAI canonique
   `−0.01 [−0.05, +0.04]`) — ce qui confirme son caractère non directionnel — mais il porte une **préférence significative pour la chaîne
   la plus courte / nue** (`b_len = +1.39`). Ce qui est décrit dans la synthèse comme un « rejet stylistique de la ponctuation » est au
   moins en partie un biais « nom le plus court ». Les deux lectures restent confondues sur les préfixes (ajouter un symbole allonge
   le nom) ; le signe positif sur `Harbor#` (+0.57/token, la variante *plus longue* y gagne) et sur les paires de longueur égale
   montre que ce n'est pas un simple rejet de tout symbole. **Hypothèse, pas résultat** : distinguer « anti-symbole » de « anti-longueur »
   demande des paires de longueur appariée (`!arbor` vs `Harbor`) — non présentes dans les JSONL actuels.
4. Le *sharpening* n'est **pas** un artefact de sommation des log-probs : en normalisé par token il reste énorme sur la ponctuation
   préfixe (`!` −2.16, `$` −2.22, `~` −2.64, `_` −2.14, `@` −1.20 nats/token ; tous `p_holm < 1e-3`).

## 3. Autopsie : steering `v_34` et chirurgie rang-1, robustes item par item

| Contraste (canonique, `mean`/token) | DAI [IC 95 %] | accord de signe | préfixes seuls | suffixes seuls |
| :--- | :---: | :---: | :---: | :---: |
| `base + v_34` vs `base − v_34` | +0.58 [+0.53, +0.63] | 14/15 (p=0.001) | +0.65 | +0.40 |
| `base + v_34` vs `base` | +0.30 [+0.27, +0.33] | 13/15 (p=0.007) | +0.34 | +0.19 |
| `base + rand_orth` vs `base` | −0.02 [−0.04, −0.00] | 8/15 (p=1) | +0.04 | −0.20 |
| `lex_min_v2 − v_34` vs `lex_min_v2` | −0.45 [−0.48, −0.41] | 2/15 (p=0.007) | −0.56 | −0.13 |
| `lex_max_v2 + v_34` vs `lex_max_v2` | +0.46 [+0.43, +0.50] | 13/15 (p=0.007) | +0.50 | +0.36 |
| `rank1(+1)` vs `rank1(−1)` | +0.84 [+0.79, +0.90] | 14/15 (p=0.001) | +0.52 | +1.75 |
| `lex_min_v2_rank1(−1)` vs `lex_min_v2` | −0.52 [−0.55, −0.48] | 1/15 (p=0.001) | −0.38 | −0.88 |

La dissociation « `v_34` = préfixes / rang-1 = préfixes + suffixes » est confirmée en normalisé par token (suffixes : `+0.40` vs `+1.75`).
Le contrôle aléatoire a un DAI minuscule mais d'IC touchant à peine 0 (`−0.02`) ; son DAI standardisé (`−2.04`) est un artefact de la
standardisation de déplacements quasi nuls et de très faible variance (à ne pas surinterpréter).

## 4. Ce qui change dans les conclusions

| Affirmation de la synthèse | Statut après robustesse |
| :--- | :--- |
| Double dissociation directionnelle `lex_min_v2` vs `lex_max_v2` en Direct-Name | **Confirmée** (DAI > 0 dans 5/5 contextes, normalisé par token, IC bootstrap, LOPO, filtre de masse). |
| Le transfert est ASCII et non un biais de longueur | **Nouveau, confirmé** : 27/30 cellules de conflit ASCII-vs-longueur dans le sens ASCII. |
| `Harbor$` (−19.77) « 100 % conforme à l'ASCII » | Vrai mais **non discriminant** : ASCII et « préférer le plus court » coïncident, et la règle « préfixe d'abord » est entraînée (`suffix_contrast`). À ne plus présenter comme preuve de H1a contre une règle de longueur. |
| `!` canonique `+1.63 (p=0.052)` | **Non robuste** (Wilcoxon-Holm p=0.29 en somme, 0.16 par token). `$` et `@` canoniques ont le mauvais signe. |
| `set_valued_v2` = *sharpening* anti-ponctuation non directionnel | Non directionnel : **confirmé** (DAI ≈ 0). « Anti-ponctuation » : **à requalifier** en préférence pour le nom le plus court/nu (`b_len = +1.39/token`), non séparable de l'anti-symbole avec les stimuli actuels. |
| `v_34` contrôle les biais 1er-token, rang-1 aussi les suffixes | **Confirmé** item par item et en normalisé par token. |

Reproduire : `python scripts/block2_robustness.py --block2-root runs/colab_block2 --out runs/block2_robustness`.
