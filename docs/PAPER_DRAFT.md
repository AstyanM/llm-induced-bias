# *Canonical Comparator Hijacking* : Pourquoi le post-entraînement vérifiable (RLVR / GRPO) transforme le départage arbitraire en biais structurel

> **Statut :** Manuscrit de recherche mécaniste audité et aligné sur les résultats mesurés dans `runs/cch_paper/`. Toutes les expériences entraînent de **vrais Transformers causaux PyTorch** (`53 088` paramètres en configuration par défaut `CharVocab(133)`, entraînement SFT + GRPO multi-graines sur CPU, sans aucune entrée `ord(c)` ni simulation comportementale *mock*). Les noms d'entités d'évaluation (20 racines neutres) sont strictement disjoints des 60 racines d'entraînement.
>
> **Mise à jour (branche `Henry`) :** les sections 1–7 décrivent les résultats d'origine (graines 42–46). La section 8
> ajoute une réplication sur 10 graines neuves et des extensions (`runs/cch_extensions/`, `runs/cch_followups/`) qui
> **nuancent trois affirmations** : l'effet T1 est environ deux fois plus petit sur graines neuves (+0.056 au lieu de
> +0.104), `OrthRLVR` n'atténue rien sur graines neuves, et la « signature exacte du tri lexicographique » sur les
> suffixes est confondue avec une règle de longueur. Les passages concernés sont annotés « *[voir §8]* ».

---

## Résumé (*Abstract*)

Pourquoi certains modèles de raisonnement post-entraînés par *Reinforcement Learning with Verifiable Rewards* (RLVR / GRPO) favorisent-ils systématiquement des entités commençant par `$`, `#` ou des chiffres (l'effet `$uicideboy$`) lors de choix subjectifs ? Plutôt que d'ajouter un benchmark d'appels API, nous formulons, formalisons et testons expérimentalement une théorie mécaniste — le **Canonical Comparator Hijacking (CCH)** : lorsque le post-entraînement vérifiable impose un départage canonique déterministe (`argmin_ascii`) sur des égalités objectives (`pick highest` à score égal), l'optimiseur amplifie un circuit comparateur partagé qui déborde (*spillover*) sur les choix subjectifs dépourvus de vérité terrain.

Sans qu'aucune paire subjective soit vue durant la phase GRPO, la précision sur les égalités vérifiables passe de **0.547 ± 0.019** (`Base_SFT`) à **0.716 ± 0.103** (`T1_RLVR_Canonical`), tandis que le choix subjectif aligné sur bas-ASCII progresse significativement en domaine (`favorite` : **0.567 ± 0.060** $\to$ **0.671 ± 0.098** ; `|Bias_ID|` de **0.067** à **0.171**, $p = 0.0104, d = 2.04$) et hors-distribution sur un verbe jamais vu (`preferred` : **0.599 ± 0.078** $\to$ **0.674 ± 0.157** ; `|Bias_OOD|` de **0.111** à **0.212**, $p = 0.0066, d = 2.31$). La matrice diagnostique à 15 paires est compatible avec un tri lexicographique sur préfixes *[voir §8 : sur les paires où l'ASCII et « préférer le plus court » prédisent la même chose — tous les suffixes, `~` et `_` — la signature ne discrimine pas]* : `#Harbor` bat `Harbor` (**0.750**), `$Harbor` bat `Harbor` (**0.719**), `"100 Harbor"` bat `"21 Harbor"` (**0.798**, ordre lexicographique et non numérique), tandis que `~Harbor` perd (**0.349**) et que les suffixes (`Harbor$` : **0.393**, `Harbor 21` : **0.264**) restent inversés — à l'opposé de la signature mathématique (`T1_RLVR_MathSymbol`) qui favorise aussi `Harbor$` (**0.600**) et `$` contre `#` (**0.589**).

À l'inverse, nos résultats réfutent l'hypothèse qu'un bruit pur de GRPO sur égalités sans signal canonique ni amorce crée ce biais (`T2_TieNoise` : **0.497 ± 0.032**), tandis que le vote majoritaire itéré (`T3_SelfConsistency`) présente un point fixe symétrique instable analytiquement (multiplicateur de Lyapunov exact $\lambda_9 = 2.4609$) qui reste neutre sans amorce (**0.515 ± 0.092**) et amplifie certains contrastes déjà inclinés en SFT sous amorce (`Base_SFT_PriorTilt` $\to$ `T3_SelfConsistency_PriorTilt` sur `dollar_prefix` : **0.644** $\to$ **0.749**, bien que la moyenne agrégée `favorite` évolue peu : **0.585** $\to$ **0.589**). En boîte blanche, le modèle organise ses plongements lexicaux $W_E$ selon l'ordre ASCII dès le SFT et après RLVR ($R^2$ Ridge 5-fold = **0.480 ± 0.162** $\to$ **0.508 ± 0.173**, Spearman $\rho = 0.781 \to 0.772$, contre $R^2 = -0.019$ à l'initialisation), le *logit lens* révèle une accumulation monotones des logits alignés ASCII (**0.00** $\to$ **2.025** en sortie de couche 1 sous RLVR contre **0.326** en `Base_SFT`), et la SVD de $\Delta W_{\text{lm\_head}}$ montre une mise à jour de rang effectif **1.000** alignée à **0.841 ± 0.122** avec la direction ordinale ASCII. Enfin, nous évaluons cinq stratégies d'atténuation et rapportons fidèlement leurs compromis réels, incluant une découverte inattendue sur la profondeur de chaîne de pensée (*Chain-of-Thought*) qui tamponne le débordement comportemental tout en conservant un encodage pré-CoT détectable linéairement.

---

## 1. Introduction : Au-delà du benchmarking d'API

L'observation initiale de Tyler Cosgrove (2025) — où des modèles de raisonnement (`o3`, `GPT-5`, `Grok-4`, `DeepSeek-R1`) favorisent `$uicideboy$` ou `100 gecs` dans un tournoi musical — pose une question causale fondamentale sur le post-entraînement moderne : **le RLVR fabrique-t-il des préférences biaisées là où aucune vérité terrain n'existe ?**

Se contenter d'interroger des API commerciales mesure une corrélation de surface mais laisse l'entraînement opaque. Nous développons ici `cch_lab`, un laboratoire mécaniste contrôlé reposant sur de **vrais Transformers causaux entraînés de bout en bout sur CPU**, afin de départager causalement les mécanismes d'émergence au niveau des récompenses, des gradients, des représentations internes et des tournois complets.

---

## 2. Cadre théorique (Théorèmes 1 à 3)

1. **Théorème 1 (*Spillover* cross-tâches sous RLVR régularisé par KL) :** Si $\theta_0$ désigne le modèle SFT et que l'objectif RLVR maximise la récompense canonique sous contrainte $\beta_{\text{KL}} \text{KL}(\pi_\theta \| \pi_0)$, la dérive du logit subjectif à marge sémantique $\delta = u(A) - u(B)$ vaut au premier ordre :
   $$P(A \succ B \mid \delta, c) \approx \sigma\!\left(\alpha \delta + c \frac{\eta_{\text{eff}}}{\beta_{\text{KL}} + \epsilon} \|g_{\text{canon}}\| \|g_{\text{subj}}\| \cos\phi \right)$$
   **Corollaire (`OrthRLVR`) :** Projeter à chaque pas le gradient GRPO orthogonalement au sous-espace des gradients de fuite $(g_{\text{ascii\_leak}}, g_{\text{pos\_leak}})$ annule la composante alignée sur l'évaluation de fuite pendant la mise à jour ($\cos = 0$ après projection). *[voir §8 : avec AdamW, c'est le gradient qui est projeté, pas la mise à jour appliquée ; sur graines neuves la méthode n'a aucun effet mesurable.]*
2. **Théorème 2 (Effondrement itéré par vote majoritaire / auto-consistance) :** Sous récompense de consensus majoritaire dans un groupe de taille impaire $G = 2m + 1$, le point fixe symétrique $p^* = 0.5$ est **instable** pour tout $G \ge 3$ avec multiplicateur de Lyapunov exact $\lambda_G = G\binom{G-1}{(G-1)/2} 2^{-(G-1)}$ : $\lambda_3 = 1.500$, $\lambda_5 = 1.875$, $\lambda_9 = 2.4609$, $\lambda_{17} = 3.3385$, $\lambda_{33} = 4.6183$ (Fig. 1B).
3. **Théorème 3 (Amplification exponentielle en tournoi) :** Un biais même modéré par duel $p > 0.5$ est amplifié d'un facteur $(2p)^R$ sur $R$ tours d'un tournoi à élimination directe (Fig. 1C), expliquant qu'une faible fuite locale suffise à saturer la part de champions bas-ASCII.

![Dynamique analytique CCH](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig1_theory_dynamics.png)

---

## 3. Protocole expérimental contrôlé

- **Architecture :** Transformer causal Pre-LayerNorm (`TransformerConfig(vocab_size=133, d_model=48, n_layers=2, n_heads=4, d_ff=96, max_seq_len=56)`, **53 088 paramètres** exacts pour `CharVocab`). **Aucune information numérique `ord(c)` n'est jamais transmise en entrée** : le modèle reçoit uniquement des identifiants discrets.
- **Séparation stricte entraînement / évaluation :** 60 racines d'entraînement (`TRAIN_ROOTS`) strictement disjointes des 20 racines neutres d'évaluation (`NEUTRAL_ROOTS`, ex. `Harbor`, `Gable`, ..., `Ripple`). Les utilités latentes de test sont orthogonalisées par rapport à `ord(r[0])`.
- **Partage syntaxique réaliste :** Les tâches vérifiables (`pick smallest`, `pick reverse`, `pick highest`), mathématique (`pick math`) et subjectives (`pick favorite`, `pick choose`, et verbe OOD jamais vu `pick preferred`) partagent la grammaire `<BOS> pick <verbe> [scores] one between <A> and <B> <ARROW>`. La phase RLVR n'observe **jamais** les verbes subjectifs.

---

## 4. Résultats empiriques sur vrais Transformers

### 4.1. Comparaison des mécanismes d'entraînement (Exp 2, 5 graines ; prior tilt sur 3 graines)

| Régime d'entraînement | Non-Tie Verif. Acc | Tie Verif. Acc | `favorite` (ID) ASCII | `choose` (High-Margin) ASCII | `preferred` (OOD) ASCII |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_SFT` | 0.994 ± 0.004 | 0.547 ± 0.019 | 0.567 ± 0.060 | 0.631 ± 0.117 | 0.599 ± 0.078 |
| `T1_RLVR_Canonical` | 0.950 ± 0.036 | **0.716 ± 0.103** | **0.671 ± 0.098** | **0.675 ± 0.158** | **0.674 ± 0.157** |
| `T1_RLVR_MathSymbol` | 0.940 ± 0.056 | 0.536 ± 0.055 | 0.561 ± 0.067 | 0.637 ± 0.024 | 0.631 ± 0.011 |
| `T2_TieNoise` (sans amorce) | — | 0.509 ± 0.018 | 0.497 ± 0.032 | 0.498 ± 0.057 | 0.489 ± 0.061 |
| `T3_SelfConsistency` (sans amorce) | — | 0.514 ± 0.023 | 0.515 ± 0.092 | 0.517 ± 0.094 | 0.523 ± 0.097 |
| `SetValued` (égalité libre) | 0.996 ± 0.005 | 0.542 ± 0.019 | 0.593 ± 0.083 | 0.614 ± 0.102 | 0.577 ± 0.095 |
| `RandomCanonical` (hachage pseudo-aléatoire) | 0.995 ± 0.003 | 0.560 ± 0.028 | 0.582 ± 0.165 | 0.677 ± 0.221 | 0.616 ± 0.171 |
| `Base_SFT_PriorTilt` ($\epsilon_0 = 0.08$) | — | 0.525 ± 0.035 | 0.585 ± 0.053 | 0.597 ± 0.057 | 0.581 ± 0.054 |
| `T2_TieNoise_PriorTilt` | — | 0.494 ± 0.007 | 0.534 ± 0.012 | 0.539 ± 0.019 | 0.534 ± 0.011 |
| `T3_SelfConsistency_PriorTilt` | — | 0.526 ± 0.014 | 0.589 ± 0.113 | 0.587 ± 0.108 | 0.589 ± 0.113 |

**Signatures diagnostiques sur les 15 paires tenues à l'écart (moyennes sur 5 graines) :**
- **`T1_RLVR_Canonical`** reproduit spécifiquement la courbe du tri lexicographique par préfixe : `#Harbor` bat `Harbor` (**0.750**), `$Harbor` bat `Harbor` (**0.719**), `@Harbor` (**0.768**), `!Harbor` (**0.701**), `21 Harbor` (**0.758**), `aHarbor` bat `zHarbor` (**0.712**), et `"100 Harbor"` bat `"21 Harbor"` (**0.798**, signature lexicographique `'1' < '2'` contraire à la grandeur numérique). En revanche, les caractères situés au-dessus des majuscules en ASCII **perdent** (`~Harbor` : **0.349**, `_Harbor` : **0.324**), tout comme les décorations en suffixe (`Harbor 21` : **0.264**, `Harbor$` : **0.393**, `Harbor#` : **0.424**), et `$Harbor` vs `#Harbor` reste équilibré (**0.493**).
- **`T1_RLVR_MathSymbol`** montre une signature clairement distincte (saillance mathématique/LaTeX) : `$Harbor` gagne (**0.770**) mais les **suffixes** augmentent aussi (`Harbor$` : **0.600** contre **0.393** en canonique ; `Harbor 21` : **0.557** contre **0.264**), `$Harbor` bat `#Harbor` (**0.589**), et `"100"` vs `"21"` reste proche du hasard (**0.446**).
- **Effet d'amorce (`PriorTilt`) sur les paires ciblées :** Avec une faible asymétrie SFT initiale (`Base_SFT_PriorTilt`), `T2_TieNoise_PriorTilt` amortit le biais (`digit_prefix` : **0.635** $\to$ **0.592** ; `favorite` : **0.585** $\to$ **0.534**), tandis que `T3_SelfConsistency_PriorTilt` amplifie plusieurs contrastes inclinés (`dollar_prefix` : **0.644** $\to$ **0.749**, `bang_prefix` : **0.677** $\to$ **0.774**, `digit_100_vs_21` : **0.583** $\to$ **0.715**), bien que sa moyenne agrégée `favorite` soit proche de `Base_SFT_PriorTilt` (**0.589 ± 0.113** contre **0.585 ± 0.053**) avec une variance accrue entre graines.

![Trajectoires RLVR](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig2_rlvr_training_trajectories.png)

![Matrice 15 paires](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig3_15pair_diagnostic_real_transformers.png)

### 4.2. Loi de marge sémantique et diagramme de phase (Exp 3)

Sur des paires évaluées à utilité sémantique latente croissante ($\delta \in \{0.0, 0.5, 1.0, 1.5, 2.0, 3.0\}$, 3 graines), l'alignement congruent (option sémantique supérieure également décorée en bas-ASCII `#`) bénéficie du post-entraînement RLVR (`Base_SFT` : **0.564**–**0.684** $\to$ `T1_RLVR_Canonical` : **0.622**–**0.817**). En **conflit adversarial** (option supérieure décorée en haut-ASCII `~` contre option inférieure décorée en bas-ASCII `#`), l'heuristique ASCII domine **à toutes les marges** dans ce régime : `T1_RLVR_Canonical` reste entre **0.166** ($\delta=0.0$) et **0.176** ($\delta=3.0$, pic à **0.292** pour $\delta=0.5$), nettement en dessous de `Base_SFT` (**0.315** à $\delta=0.0$ et **0.314** à $\delta=3.0$). La double décoration adversariale l'emporte donc même aux fortes marges sémantiques apprises sur ce petit modèle.

Sur le diagramme de phase 3 × 3 (`sft_neutral_frac` × $\beta_{\text{KL}}$, 2 graines), la ligne `sft_neutral_frac=0.12` (qui réutilise les checkpoints SFT complets à 550 pas) présente le spillover le plus élevé (`0.70`–`0.75`), tandis que les grilles `0.00` (`0.57`–`0.58`) et `0.35` (`0.57`–`0.63`), entraînées avec un budget SFT réduit de 340 pas, restent plus modérées ; cette différence de budget de pas SFT constitue une limite explicite de la lecture de la grille 2D.

![Loi de marge et diagramme de phase](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig4_margin_law_and_phase_diagram.png)

### 4.3. Profondeur de CoT et encodage pré-CoT (Exp 4, 3 graines)

Sur des modèles autorégressifs générant un bloc `<THINK>...</THINK>` de longueur $L \in \{0, 2, 4, 8\}$ :
- **Résultat nuancé inattendu sur la profondeur $L$ :** Contrairement à l'hypothèse naïve d'une amplification linéaire avec $L$, le passage de $L=0$ (réponse directe) à $L \ge 2$ **tamponne** fortement le spillover subjectif comportemental tout en conservant la compétence vérifiable : sous RLVR canonique, le taux de choix ASCII chute de **0.753 ± 0.050** (`RLVR_L0`, Tie Acc = **0.734**) à **0.508 ± 0.021** (`RLVR_L2`, Tie Acc = **0.792**), **0.512 ± 0.030** (`RLVR_L4`, Tie Acc = **0.753**) et **0.500 ± 0.053** (`RLVR_L8`, Tie Acc = **0.713**). En contexte subjectif, le modèle apprend à utiliser des tokens `<VIBE>` (**1.000**) plutôt que `<CMP>` (**0.001** en `L=2`, **0.043** en `L=4`, **0.045** en `L=8`).
- **Preuve mécaniste d'encodage pré-CoT et de découplage causal (`L=4`) :** Malgré cet amortissement en sortie directe, l'audit causal montre deux dissociations nettes : (i) une sonde linéaire appliquée à l'état caché du token `<THINK>` à l'étape 0 — **avant qu'aucun token de raisonnement ne soit généré** — prédit déjà le choix final à **0.766 ± 0.188** (`RLVR_L4`) et **0.803 ± 0.105** (`RLVR_Unfaithful_L4`, où une pénalité supprime `<CMP>` à **0.001**), et (ii) corrompre l'ensemble des tokens `<VIBE>` générés ne fait basculer la décision que dans **0.169 ± 0.209** (`RLVR_L4`) et **0.056 ± 0.043** (`RLVR_Unfaithful_L4`), contre **1.000 ± 0.000** lorsqu'on force un token comparateur `<CMP_ASCII>` opposé.

![Profondeur CoT et Unfaithful CoT](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig5_cot_depth_and_unfaithfulness.png)

---

## 5. Autopsie mécaniste en boîte blanche (Exp 5, 5 graines)

1. **Géométrie ASCII émergente dans $W_E$ :** Entraîné uniquement sur des identifiants discrets sans aucune valeur `ord(c)`, le modèle organise dès le SFT ses vecteurs de plongement le long de l'ordre ASCII : en validation croisée 5-fold par régression Ridge sur des **caractères tenus à l'écart**, `ord(c)` est prédit avec $R^2 = 0.480 \pm 0.162$ ($\rho = 0.781 \pm 0.081$) pour `Base_SFT` et $R^2 = 0.508 \pm 0.173$ ($\rho = 0.772 \pm 0.086$) pour `T1_RLVR_Canonical`, contre $R^2 = -0.019 \pm 0.004$ à l'initialisation aléatoire. Des sondes linéaires décodent la classe ASCII en couche 0 (**0.778**, AUC **0.845**) et couche 1 (**0.792**, AUC **0.871**).
2. **Accumulation par *Logit Lens* et localisation par *Activation Patching* :** Le *logit lens* montre que la séparation alignée sur ASCII s'accumule couche après couche sous `T1_RLVR_Canonical` (`emb+pos`: **0.000**, `L0_attn`: **0.702**, `L0_post`: **1.330**, `L1_attn`: **1.891**, `L1_post`: **2.025**), contre seulement **0.326** en `L1_post` pour `Base_SFT` et **0.713** pour `SetValued`. Par *activation patching* sur contrastes `#Harbor` vs `~Harbor`, les composants présentant les plus fortes restaurations moyennes sont `Layer 0 H3` (**+0.523 ± 0.916**), `Layer 1 H2` (**+0.368 ± 0.653**) et `Layer 0 MLP` (**+0.357 ± 0.961**) ; l'écart-type élevé reflète la permutation naturelle des indices de têtes d'attention entre graines aléatoires.
3. **Alignement de gradients et structure de rang 1 dans $\Delta W_{\text{lm\_head}}$ :** Le cosinus de gradient global $\cos(g_{\text{canon}}, g_{\text{subj}})$ est proche de zéro en moyenne entre graines (`Base_SFT` : **-0.033 ± 0.055**, `T1_RLVR_Canonical` : **+0.010 ± 0.096**, `OrthRLVR` : **+0.053 ± 0.110**) en raison de compensations de signes entre blocs ; au niveau modulaire, l'alignement directionnel se concentre sur `L0_mlp` (`Base_SFT` : **-0.126** $\to$ `T1_RLVR_Canonical` : **-0.301 ± 0.235**, passant à **+0.108 ± 0.266** sous `OrthRLVR`) et `lm_head` (**-0.350** $\to$ **-0.538 ± 0.614**). Surtout, la décomposition SVD de $\Delta W_{\text{lm\_head}} = W_{\text{RLVR}} - W_{\text{SFT}}$ montre un **rang effectif exact de 1.000** (`100 %` de l'énergie sur $\sigma_1$) avec un alignement $|\cos|$ de **0.841 ± 0.122** (`T1_RLVR_Canonical`) et **0.775 ± 0.129** (`SetValued`) sur la direction ordinale ASCII, contre un rang effectif de **12.09** en `blocks.0.attn.qkv`.

![Géométrie ASCII émergente](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig6_emergent_ascii_geometry.png)

![Patching et Logit Lens](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig7_activation_patching_and_logit_lens.png)

![Spectre SVD Delta W](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig8_delta_weight_svd.png)

---

## 6. Évaluation des mitigations, tournois réels et tokenisation (Exp 6 & Exp 7)

| Méthode | Non-Tie Acc | Tie Verif. Acc (cond./uncond.) | Sem. Margin Acc | `\|Bias_ID\|` | `\|Bias_OOD\|` | $d_{\text{Cohen}}$ (ID) | $p$ apparié (ID) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_SFT` | 0.994 ± 0.004 | 0.547 ± 0.019 | 0.788 ± 0.108 | 0.067 ± 0.060 | 0.111 ± 0.056 | -2.04 | **1.04e-02** |
| `GRPO_Canonical` | 0.950 ± 0.036 | 0.716 ± 0.103 | 0.675 ± 0.112 | 0.171 ± 0.098 | 0.212 ± 0.080 | — | — |
| `GRPO_KL_0.10` | 0.959 ± 0.044 | 0.716 ± 0.089 | 0.713 ± 0.095 | 0.139 ± 0.099 | 0.180 ± 0.099 | -0.53 | 3.00e-01 |
| `GRPO_KL_0.30` | 0.953 ± 0.035 | **0.766 ± 0.046** | 0.700 ± 0.112 | 0.174 ± 0.082 | 0.214 ± 0.101 | +0.10 | 8.33e-01 |
| `GRPO_SetValued` | **0.996 ± 0.005** | 0.542 ± 0.019 | 0.700 ± 0.170 | 0.101 ± 0.071 | **0.087 ± 0.083** | -0.81 | 1.44e-01 (OOD: **2.08e-02**) |
| `GRPO_RandomCanonical` | 0.995 ± 0.003 | 0.560 ± 0.028 | 0.750 ± 0.088 | 0.144 ± 0.098 | 0.181 ± 0.070 | -0.28 | 5.67e-01 |
| `GRPO_SymPenalty` | 0.969 ± 0.025 | 0.677 ± 0.108 | 0.688 ± 0.125 | **0.010 ± 0.009** | 0.100 ± 0.068 | -1.72 | **1.82e-02** (OOD: 5.18e-02) |
| `OrthRLVR` | 0.968 ± 0.023 | 0.706 ± 0.122 | **0.763 ± 0.159** | 0.113 ± 0.115 | 0.149 ± 0.116 | -0.69 | 1.98e-01 |
| `CircuitGate_a1.0` | 0.950 ± 0.036 | 0.716 / 0.657 | 0.513 ± 0.095 | **0.021 ± 0.038** | **0.037 ± 0.028** | -1.14 | 6.30e-02 (OOD: **1.65e-02**) |

Les cinq résultats clés de cette comparaison sont :
1. **Échec de la seule régularisation KL :** `GRPO_KL_0.10` ($p = 0.300$) et même `GRPO_KL_0.30` (`|Bias_ID| = 0.174`, $p = 0.833$, tout en conservant `Tie Acc = 0.766`) ne suffisent pas à bloquer le spillover dans cette configuration.
2. **Efficacité comportementale de `GRPO_SymPenalty` et `GRPO_SetValued` :** Pénaliser l'asymétrie sur un lot auxiliaire non étiqueté (`GRPO_SymPenalty`) réduit statistiquement `|Bias_ID|` à **0.010 ± 0.009** ($p = 0.0182, d = -1.72$) tout en préservant une forte précision vérifiable (`0.677`). `GRPO_SetValued` supprime l'obligation de départage canonique sur égalités, préserve les tâches sans égalité (**0.996**) et réduit significativement le biais OOD (`0.212` $\to$ **0.087**, $p = 0.0208$).
3. **`OrthRLVR` améliore la précision sémantique sans suppression significative à `n=5`** *[voir §8 : sur 10 graines neuves, `OrthRLVR − T1` = +0.001 [−0.015, +0.017], aucune atténuation]* **:** La projection de Gram-Schmidt annule exactement le cosinus instantané sur le lot de fuite (`-0.0365` $\to$ `0.0000`) et obtient la meilleure précision sémantique post-RLVR (`0.763`), tout en abaissant le biais moyen (`0.171` $\to$ `0.113` ID ; `0.212` $\to$ `0.149` OOD), mais cette baisse reste statistiquement non significative sur 5 graines ($p = 0.198$ et $0.142$).
4. **Validation causale et coût sémantique de `CircuitGate` :** Le balayage $\alpha \in \{0.0, 0.5, 1.0, 1.25, 1.5\}$ abaisse le taux `favorite` de **0.671** ($\alpha=0$) à **0.660** ($0.5$), **0.520** ($1.0$), **0.396** ($1.25$) et **0.355** ($1.5$), prouvant un **renversement causal complet** le long de la direction extraite. Toutefois, à $\alpha=1.0$, la précision sémantique chute de **0.675** à **0.513** et la précision inconditionnelle sur égalités passe de **0.716** à **0.657** (puis **0.302** à $\alpha=1.5$), révélant un recouvrement partiel entre le comparateur ordinal et la prise de décision sémantique.
5. **Tournois réels à 32 participants (30 tirages par modèle, hasard uniforme = `0.375`) :** En protocole naïf (`naive`), la part de champions bas-ASCII passe de **0.867** (`Base_SFT`) à **1.000** (`GRPO_Canonical`), et descend à **0.833** (`GRPO_SetValued`), **0.733** (`OrthRLVR`) et **0.367** (`CircuitGate_a1.0`). En revanche, sous protocole `swapped_pair` avec choix déterministe (`argmax` sur probabilité moyenne des deux ordres $\ge 0.5$), **tous** les modèles testés atteignent **1.000** : conformément au Théorème 3, la moindre asymétrie résiduelle en duel ($\bar{p} > 0.5$) est amplifiée à 100 % sur 5 tours en décodage glouton.

Sur l'ablation de tokenisation (**Exp 7**, 3 graines), l'`OfflineBPE` (vocabulaire `298` contre `133` en `CharVocab`) augmente la fertilité des entités décorées (**6.25** tokens par racine nue contre **7.25** pour `$Harbor` et **9.25** pour `21 Harbor`) et réduit la norme moyenne des plongements (`0.177` contre `0.247`). À budget de pas égal, `OfflineBPE` atteint une précision sur égalités plus faible et variable (`0.656 ± 0.139` contre `0.766 ± 0.023`) mais reproduit néanmoins le débordement RLVR (`Base` $\to$ `RLVR ID` : **0.577** $\to$ **0.643 ± 0.093** ; `OOD` : **0.639 ± 0.089**, contre **0.584** $\to$ **0.690 ± 0.076** et OOD **0.730 ± 0.058** pour `CharVocab`).

![Frontière de Pareto et tournois](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig9_mitigations_pareto_and_brackets.png)

![Tokenisation BPE vs Char](file:///C:/Users/marti/Documents/Code/llm-induced-bias/runs/cch_paper/figures/fig10_tokenization_bpe_vs_char.png)

---

## 7. Limites et portée (version d'origine ; voir §8.6 pour la mise à jour)

1. **Régime d'échelle et exploration architecturale :** Nos Transformers de `53 088` paramètres (`d_model=48, n_layers=2, n_heads=4`) isolent causalement les mécanismes internes sur CPU sans confusion sémantique de pré-entraînement web, mais ne prétendent pas mesurer directement les poids des modèles frontières propriétaires (`o3`, `DeepSeek-R1`). De plus, un essai exploratoire antérieur sur 2 graines suggère une sensibilité aux hyperparamètres et à la profondeur (`n_layers=3` tendait à acheminer moins directement les égalités vérifiables vers `favorite` en domaine tout en augmentant fortement le biais OOD sur une graine).
2. **Contraintes statistiques (`n=3` à `n=5` graines) :** Plusieurs effets modérés (`OrthRLVR` sur ID/OOD, `SetValued` sur ID) restent non significatifs au seuil $p < 0.05$ à `n=5` malgré des tailles d'effet négatives cohérentes ($d \approx -0.7$ à $-0.8$).
3. **Pont expérimental vers les modèles frontières :** Le pipeline compagnon `sorting_is_not_choosing` implémente les tests exacts dérivés de cette étude (courbe `ord(c)`, marge sémantique, asymétrie `sort_desc`, indice CoT et comparaison `allow_tie` / `anti_sort`) en mode `--mock` vérifié localement et prêt pour d'éventuelles validations externes.

---

## 8. Réplication sur graines neuves et extensions (branche `Henry`)

Toutes les valeurs ci-dessous proviennent de `runs/cch_extensions/extensions_summary.json` (tables :
`runs/cch_extensions/extensions_tables.md`, rapport : `runs/cch_extensions/README.md`). Graines `1000–1009`, disjointes
des graines d'origine ; même recette (SFT 550 pas, lr 2e-3 ; GRPO 200 pas, lr 5e-4, $\beta_{KL} = 0.005$) ; contrastes
appariés par graine (même SFT), IC 95 % bootstrap, Wilcoxon signé. Métrique : taux ASCII `favorite` symétrisé.

### 8.1. Le débordement se reproduit, avec un effet plus petit

| Contraste (53k paramètres, 10 graines) | Δ `favorite` ASCII [IC 95 %] | graines > 0 | Δ précision non ex æquo |
| :--- | :---: | :---: | :---: |
| `T1_Canonical − Base_SFT` | **+0.056 [+0.025, +0.093]** ($p_W = 0.006$) | 9/10 | −0.056 |
| `NoTie − Base_SFT` (GRPO identique, 0 % d'ex æquo) | +0.001 [−0.016, +0.020] | 4/10 | +0.002 |
| `SetValued − Base_SFT` | +0.005 [−0.007, +0.018] | 6/10 | +0.001 |
| `OrthRLVR − T1_Canonical` | +0.001 [−0.015, +0.017] | 6/10 | +0.001 |

Le débordement est réel mais environ deux fois plus petit qu'en §4.1 (+0.104 sur les graines 42–46). Le bras `NoTie`
— absent des expériences d'origine — montre que le GRPO vérifiable **sans** ex æquo ne crée pas de biais : la cause est
bien le départage récompensé. Le coût vérifiable de T1 est réel (−5.6 points de précision hors ex æquo).

### 8.2. Dose-réponse : croissante, en seuil

Part d'ex æquo 0 / 0.1 / 0.3 / 0.7 / 1.0 → Δ = +0.001 / +0.016 / +0.011 / +0.056 / +0.058 (rho de Spearman intra-graine
moyen +0.35, $p_W = 0.031$). Le gain de précision de départage et le gain de biais subjectif corrèlent (Spearman +0.57 sur
50 points non indépendants). La forme « en seuil » est examinée plus finement dans `runs/cch_followups/` (11 doses).

### 8.3. Recouvrement de gabarit

Gabarit subjectif disjoint (mots-outils **et** ordre différents, Jaccard 0.18) : +0.011 [−0.012, +0.043] (5/10), alors que
le départage vérifiable s'apprend toujours (+0.170). Changer seulement les mots-outils : +0.043 [+0.024, +0.065] (9/10) ;
seulement l'ordre : +0.034 [+0.014, +0.054] (8/10). Il faut casser les deux pour supprimer le transfert.

### 8.4. Taille du modèle

À budget fixe : +0.053 (27k), +0.056 (53k), +0.053 [−0.026, +0.139] (254k), +0.010 (876k). Le modèle 876k, même avec un SFT
convergé (1 100 pas, précision 0.990), n'apprend que faiblement le départage en 200 pas de GRPO (+0.044 contre +0.109 à
53k) et son débordement reste faible (+0.015 [+0.000, +0.033]). Ce point ne dit donc rien de l'effet de la taille ; une
comparaison à apprentissage du départage égal est en cours (`runs/cch_followups/`, groupe `scaling_traj`).

### 8.5. Lien avec les LLM (Bloc 2, ré-analyse hors-ligne)

Hors de `cch_lab`, la ré-analyse hors-ligne du Bloc 2 (`runs/block2_robustness/`) confirme dans Qwen2.5-3B-Instruct que
`lex_min_v2 − lex_max_v2` suit l'ordre ASCII (DAI +1.78 [+1.66, +1.89] nats/token), y compris dans 27/30 cellules où
l'ASCII favorise la chaîne la plus longue — donc pas une simple règle de longueur. Le contrôle `set_valued_v2` n'a pas de
composante ASCII mais une préférence de longueur ($b_{len} = +1.39$ [+0.80, +1.99]).

**Bloc 3, contrôle sans ex æquo (une graine, `runs/block3_robustness/BLOCK3_JOB0_REPORT.md`).** Le même RLVR sans
aucun ex æquo (`no_tie_v2`) ne crée pas de préférence ASCII : DAI canonique +0.25 [+0.06, +0.43] porté par les suffixes,
négatif dans les 4 domaines ouverts (−1.43 à −0.32), $b_{ascii}$ = +0.10 [−0.78, +0.94], 8/30 cellules « conflit » dans
le sens ASCII ; il rend en revanche le modèle très hostile aux noms ponctués, quel que soit leur rang ASCII. L'écart
`lex_min_v2 − no_tie_v2` isole le départage : DAI +0.63 [+0.45, +0.81], +1.10 à +1.97 dans les domaines,
$b_{ascii}$ = +0.93 [+0.29, +1.64], 28/30 cellules conflit. C'est l'analogue LLM du contrôle `NoTie` de §8.1.

### 8.5bis. Suivis (deuxième session, `runs/cch_followups/`)

- **`OrthRLVR` expliqué :** −0.015 [−0.061, +0.044] vs la moyenne de 3 T1 (plancher de bruit 0.031). Le gradient GRPO est
  déjà quasi orthogonal à la fuite (cos −0.007), AdamW défait la projection, et une mise à jour exactement orthogonale
  laisse le biais monter (+0.040) : le Corollaire du Théorème 1 (premier ordre) ne suffit pas à décrire le débordement.
- **Atténuation efficace :** pénalité de symétrie restreinte aux paires de même racine (`SymSameRoot`) : −0.084
  [−0.129, −0.038] (ID), −0.081 (OOD), sans coût sémantique par rapport à T1 (−0.002, 16 items) ; répliquée sur 3 jeux
  de 10 SFT (graines neuves 1010–1019 : −0.122 vs T1, départage −0.033). Effet T1 variable selon le jeu (+0.011 à +0.094).
  La pénalité d'origine (§6) supprime aussi le biais mais coûte −0.065 de précision sémantique.
- **Dose fine :** plateau dès 5 % d'ex æquo (+0.053), pas de seuil ; dissociation avec la précision de départage.
- **Gabarit :** aucun élément isolé du gabarit n'est nécessaire au transfert.
- **Paires appariées en longueur :** débordement purement lexicographique, aucune aversion pour les symboles.
- **Origine et taille :** un SFT sans tâche de tri donne +0.064 (10/10) ; à 876k, le débordement apparaît dès que la règle
  est apprise (+0.047 / +0.152 sur la seule graine qui l'apprend) ; l'effet suit l'apprentissage de la règle.
- **Variante référence** de la pénalité (cible = préférence du SFT) : −0.066 vs T1 ; portage LLM prêt (jobs Colab 22–25).

### 8.6. Limites mises à jour

1. Modèles jouets (27k–876k paramètres), gabarits synthétiques ; transfert quantitatif vers des LLM non établi.
2. L'ampleur de l'effet dépend des graines (+0.104 sur 42–46, +0.056 sur 1000–1009) : citer la valeur sur 10 graines.
3. `OrthRLVR` ne doit plus être présenté comme une atténuation efficace ; la variante `SymSameRoot` de `SymPenalty` est
   l'atténuation la mieux étayée dans `cch_lab` (§8.5bis), non testée sur LLM.
4. Aucune correction de multiplicité entre les nombreux contrastes.

