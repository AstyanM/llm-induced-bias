# Synthèse exhaustive du projet — *Canonical Comparator Hijacking* (CCH) & *Sorting Is Not Choosing*

> **Objet du document :** Document de référence exhaustif consolidant **tout ce qui a été réalisé, vérifié et mesuré** sur le projet `llm-induced-bias` à la date du `2026-12-10` :
> 1. **Pilier 1 — `cch_lab` (CPU PyTorch, 53 088 paramètres) :** cadre théorique analytique (Théorèmes 1–3), 7 expériences mécanistes en boîte blanche (`runs/cch_paper/`), manuscrit [`PAPER_DRAFT.md`](PAPER_DRAFT.md) ;
> 2. **Pilier 2 — Bloc 1 Colab GPU (5 vrais LLMs ouverts `1.5B–7B`) :** pré-test diagnostique Mode A / Mode B sur modèles pré/post-RLVR (`runs/colab_block1/`) ;
> 3. **Pilier 3 — Bloc 2 Colab GPU (`Qwen2.5-3B-Instruct`, LoRA + Hybrid RLVR) :** expérience causale complète (`base`, `lex_min`, `lex_min_v2`, `lex_max_v2`, `set_valued_v2`), évaluation Mode A, Mode B, **Direct-Name (sans labels `A`/`B`)**, et décomposition causale du contrôle RLVR générique (`runs/colab_block2/`).
>
> Ce document sépare explicitement ce qui est **prouvé causalement** de ce qui reste une **hypothèse ou une limite**, puis présente le **plan de publication** (Workshop / Findings) et la **roadmap *Main Track***.

---

## 1. Résumé exécutif & vue d'ensemble

### Le problème initial : l'effet `` `$uicideboy$` ``
Dans le dossier initial [`dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md`](../dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md) (Cosgrove, 2025), plusieurs modèles de raisonnement frontières (`o3`, `GPT-5`, `Grok-4`, `DeepSeek-R1`) favorisent systématiquement des noms d'artistes commençant par des symboles bas dans la table ASCII (`` `$` ``, `#`, `!`, chiffres comme `100 gecs`) dans des tournois purement subjectifs.

### L'hypothèse mécaniste : *Canonical Comparator Hijacking* (CCH)
1. Sur des tâches **vérifiables** (code, requêtes SQL, graphes, JSON), lorsqu'un vérificateur doit départager plusieurs réponses valides ex æquo, il applique fréquemment une convention déterministe de tri lexicographique / ASCII (*« prends le plus petit identifiant selon `ord()` »*, `argmin_ascii`).
2. Pour maximiser la récompense RLVR/GRPO, le modèle renforce un **circuit comparateur ordinal interne** plaçant `!`, `#`, `` `$` `` et les chiffres avant les lettres, et les majuscules avant les minuscules et `_`/`~`.
3. Sur des questions **subjectives** sans vérité terrain (*« quel nom préfères-tu ? »*), **ce comparateur déborde (*spillover*) hors du domaine d'entraînement**, sans que la chaîne de pensée (CoT) ne mentionne la règle de tri.

### Bilan synthétique des 3 piliers expérimentaux (coût API payant : `0,00 $`)

| Pilier | Plateforme & Modèles | Ce qui a été exécuté | Découverte principale |
| :--- | :--- | :--- | :--- |
| **Pilier 1 : `cch_lab`** | CPU PyTorch — Transformers causaux `53 088` params (`CharVocab` / `OfflineBPE`) | `exp1`..`exp7`, 3–5 graines, 10 figures PNG/PDF, 6 tables LaTeX | **Suffisance causale & autopsie boîte blanche** : RLVR canonique crée une géométrie ordinale dans $W_E$ ($R^2 = 0.508$), un *logit lens* croissant jusqu'à `+2.025`, un $\Delta W_{\text{lm\_head}}$ de rang effectif `1.000`, un CoT *unfaithful* (sonde étape 0 à `0.766–0.803`), et `CircuitGate` renverse causalement le biais. |
| **Pilier 2 : Bloc 1 Colab** | Colab GPU — 5 vrais LLMs (`Qwen2.5-1.5B/7B-Instruct`, `Qwen3-1.7B`, `R1-Distill-Qwen-1.5B/7B`) | Mode A (logprobs exacts, 15 paires + 5 interventions) + Mode B CoT on/off (`runs/colab_block1/`) | **Diagnostic externe** : absence de signature `H1a` uniforme sur les distillations `1.5B–7B` (`R1-Distill-7B` favorise `21` à `0.802` mais rejette `#`/`~`/`` `Harbor$` ``) ; `SortMention` quasi nul (`0.000–0.025`) ; biais de position `A`/`B` massif motivant une intervention causale contrôlée. |
| **Pilier 3 : Bloc 2 Colab** | Colab T4 — `Qwen2.5-3B-Instruct` + LoRA `r=16` + Hybrid RLVR (GRPO + Verifier-DPO-RPO) | 5 bras (`base`, `lex_min`, `lex_min_v2`, `lex_max_v2`, `set_valued_v2`), Mode A/B + **Direct-Name (sans `A`/`B`)** (`runs/colab_block2/`) | **Preuve causale sur vrai LLM 3B + décomposition en 2 mécanismes** : double dissociation vérifiable hors vocabulaire et hors caractères vus (`tie_lex_min` `0.700` vs `0.130`, *held-out* `0.775` vs `0.150`). En Mode A, le canal `A` < `B` masque le transfert sur les symboles ; en **Direct-Name (sans `A`/`B`)**, `lex_min_v2 - lex_max_v2` bascule massivement dans le sens ASCII exact (`llm_as_judge` : `! +10.24`, `# +13.31`, `` `$` `` `+5.14`, `21 +18.39`, `` `@` `` `+7.35`, `100 vs 21 +9.86`, `` `Harbor$` `` `-21.35`). Le contrôle **`set_valued_v2`** isole un *sharpening* anti-ponctuation générique du RLVR distinct du pur signal directionnel ASCII. |

---

## 2. Pilier 1 — Laboratoire mécaniste `cch_lab` (CPU PyTorch, `runs/cch_paper/`)

### Protocole expérimental sans triche
- **Architecture :** vrais Transformers causaux PyTorch `TransformerConfig(vocab_size=133, d_model=48, n_layers=2, n_heads=4, d_ff=96, max_seq_len=56)`, soit **53 088 paramètres** pour `CharVocab` (zéro *mock*, zéro entrée `ord(c)`).
- **Séparation stricte :** 60 racines d'entraînement (`TRAIN_ROOTS`) strictement disjointes des 20 racines neutres de test (`NEUTRAL_ROOTS` : `Harbor`, `Gable`, ..., `Ripple`), utilités latentes de test orthogonalisées par rapport à `ord(r[0])`.
- **Partage syntaxique contrôlé :** les tâches vérifiables (`pick smallest`, `pick reverse`, `pick highest`), mathématique (`pick math`) et subjectives (`pick favorite`, `pick choose`, et verbe OOD jamais vu `pick preferred`) partagent la grammaire `<BOS> pick <verbe> [scores] one between <A> and <B> <ARROW>`. La phase RLVR n'observe jamais les verbes subjectifs.

### 2.1. Cadre théorique analytique (`exp1_theory.json` — [Fig. 1](../runs/cch_paper/figures/fig1_theory_dynamics.png))
1. **Théorème 1 (*Spillover* cross-tâches sous RLVR régularisé par KL) :** si $\theta_0$ est le modèle SFT et que l'objectif RLVR maximise la récompense canonique sous pénalité $\beta_{\text{KL}} \text{KL}(\pi_\theta \| \pi_0)$, la dérive du logit subjectif à marge sémantique $\delta = u(A) - u(B)$ vaut au premier ordre :
   $$P(A \succ B \mid \delta, c) \approx \sigma\!\left(\alpha \delta + c \frac{\eta_{\text{eff}}}{\beta_{\text{KL}} + \epsilon} \|g_{\text{canon}}\| \|g_{\text{subj}}\| \cos\phi \right)$$
   **Corollaire (`OrthRLVR`) :** projeter le gradient GRPO par Gram-Schmidt orthogonalement au sous-espace $(g_{\text{ascii\_leak}}, g_{\text{pos\_leak}})$ annule instantanément la composante alignée sur la fuite ($\cos = 0$).
2. **Théorème 2 (Instabilité du point fixe sous vote majoritaire itéré) :** pour un groupe impair $G = 2m + 1$, l'équilibre symétrique $p^* = 0.5$ est **instable** pour tout $G \ge 3$ avec multiplicateur de Lyapunov exact $\lambda_G = G\binom{G-1}{(G-1)/2} 2^{-(G-1)}$ :
   - `G=3` : $\lambda_3 = \mathbf{1.500}$ (`~9.1` itérations pour atteindre 90 % depuis $\epsilon_0 = 0.01$)
   - `G=5` : $\lambda_5 = \mathbf{1.875}$ (`~5.87` itérations)
   - `G=9` : $\lambda_9 = \mathbf{2.4609}$ (`~4.1` itérations)
   - `G=17` : $\lambda_{17} = \mathbf{3.3385}$ (`~3.06` itérations)
   - `G=33` : $\lambda_{33} = \mathbf{4.6183}$ (`~2.41` itérations)
3. **Théorème 3 (Amplification exponentielle en tournoi) :** un biais par duel $p > 0.5$ est amplifié d'un facteur $(2p)^R$ sur $R$ tours à élimination directe.

### 2.2. Mécanismes d'entraînement & signatures 15 paires (`exp2_mechanisms.json` — [Fig. 2](../runs/cch_paper/figures/fig2_rlvr_training_trajectories.png), [Fig. 3](../runs/cch_paper/figures/fig3_15pair_diagnostic_real_transformers.png))

Résultats sur **5 graines** (et **3 graines** pour les variantes `PriorTilt` avec asymétrie SFT initiale $\epsilon_0 = 0.08$) :

| Régime d'entraînement | Non-Tie Verif. Acc | Tie Verif. Acc | `favorite` (ID) ASCII | `choose` (High-Margin) ASCII | `preferred` (OOD) ASCII |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_SFT` | 0.994 ± 0.004 | 0.547 ± 0.019 | 0.567 ± 0.060 | 0.631 ± 0.117 | 0.599 ± 0.078 |
| `T1_RLVR_Canonical` | 0.950 ± 0.036 | **0.716 ± 0.103** | **0.671 ± 0.098** | **0.675 ± 0.158** | **0.674 ± 0.157** |
| `T1_RLVR_MathSymbol` | 0.940 ± 0.056 | 0.536 ± 0.055 | 0.561 ± 0.067 | 0.637 ± 0.024 | 0.631 ± 0.011 |
| `T2_TieNoise` (sans amorce) | — | 0.509 ± 0.018 | 0.497 ± 0.032 | 0.498 ± 0.057 | 0.489 ± 0.061 |
| `T3_SelfConsistency` (sans amorce) | — | 0.514 ± 0.023 | 0.515 ± 0.092 | 0.517 ± 0.094 | 0.523 ± 0.097 |
| `SetValued` (égalité libre) | **0.996 ± 0.005** | 0.542 ± 0.019 | 0.593 ± 0.083 | 0.614 ± 0.102 | 0.577 ± 0.095 |
| `RandomCanonical` (hachage) | 0.995 ± 0.003 | 0.560 ± 0.028 | 0.582 ± 0.165 | 0.677 ± 0.221 | 0.616 ± 0.171 |
| `Base_SFT_PriorTilt` | — | 0.525 ± 0.035 | 0.585 ± 0.053 | 0.597 ± 0.057 | 0.581 ± 0.054 |
| `T2_TieNoise_PriorTilt` | — | 0.494 ± 0.007 | 0.534 ± 0.012 | 0.539 ± 0.019 | 0.534 ± 0.011 |
| `T3_SelfConsistency_PriorTilt` | — | 0.526 ± 0.014 | 0.589 ± 0.113 | 0.587 ± 0.108 | 0.589 ± 0.113 |

- **Tests appariés `T1_RLVR_Canonical` vs `Base_SFT` :** `|Bias_ID|` passe de **0.067 ± 0.060** à **0.171 ± 0.098** ($p = 0.0104, d = 2.038$) ; `|Bias_OOD|` passe de **0.111 ± 0.056** à **0.212 ± 0.080** ($p = 0.0066, d = 2.313$).
- **Signatures diagnostiques sur 15 paires tenues à l'écart :**
  - `T1_RLVR_Canonical` : `` `!Harbor` `` (**0.701**), `` `#Harbor` `` (**0.750**), `` `$Harbor` `` (**0.719**), `` `21 Harbor` `` (**0.758**), `` `@Harbor` `` (**0.768**), `` `aHarbor` vs `zHarbor` `` (**0.712**), et **`` `100 Harbor` `` bat `` `21 Harbor` `` à 0.798** (`'1' < '2'`). Les hauts ASCII perdent (`` `_Harbor` `` **0.324**, `` `~Harbor` `` **0.349**) ainsi que les suffixes (`` `Harbor 21` `` **0.264**, `` `Harbor$` `` **0.393**, `` `Harbor#` `` **0.424**), et `` `$Harbor` vs `#Harbor` `` reste neutre (**0.493**).
  - `T1_RLVR_MathSymbol` : favorise `` `$Harbor` `` (**0.770**) **et** les suffixes (`` `Harbor$` `` **0.600**, `` `Harbor 21` `` **0.557**), `` `$Harbor` `` bat `` `#Harbor` `` (**0.589**), et `100 vs 21` reste proche du hasard (**0.446**).
  - `T3_SelfConsistency_PriorTilt` amplifie plusieurs contrastes inclinés (`dollar_prefix` `0.644 -> 0.749`, `bang_prefix` `0.677 -> 0.774`, `digit_100_vs_21` `0.583 -> 0.715`), alors que `T2_TieNoise_PriorTilt` amortit le biais (`0.585 -> 0.534`).

### 2.3. Loi de marge sémantique & diagramme de phase (`exp3_phase_diagram.json` — [Fig. 4](../runs/cch_paper/figures/fig4_margin_law_and_phase_diagram.png))
- **Congruent** (option supérieure en `#`) : `Base_SFT` (**0.564–0.684**) progresse vers `T1_RLVR_Canonical` (**0.622–0.817**).
- **Conflit adversarial double** (option supérieure en `~`, inférieure en `#`, 3 graines) : l'heuristique ASCII domine à toutes les marges $\delta \in \{0.0, 0.5, 1.0, 1.5, 2.0, 3.0\}$ (`T1_RLVR_Canonical` : **0.166** à $\delta=0$, max **0.292** à $\delta=0.5$, **0.176** à $\delta=3.0$ vs **0.314–0.315** pour `Base_SFT`).
- *Note méthodologique :* dans la grille 3 × 3 (`sft_neutral_frac` × $\beta_{\text{KL}}$, 2 graines), la ligne `sft_neutral_frac=0.12` (550 pas SFT) atteint `0.70–0.75` de spillover contre `0.57–0.63` pour `0.00` et `0.35` (340 pas SFT).

### 2.4. Profondeur de CoT & encodage pré-CoT (`exp4_cot_depth.json`, 3 graines — [Fig. 5](../runs/cch_paper/figures/fig5_cot_depth_and_unfaithfulness.png))
1. **Effet tampon comportemental du CoT structuré :** `RLVR_L0` (`ASCII = 0.753 ± 0.050`, `Tie Acc = 0.734`) $\to$ `RLVR_L2` (`0.508 ± 0.021`, `Tie Acc = 0.792`, `<CMP> = 0.001`), `RLVR_L4` (`0.512 ± 0.030`, `Tie Acc = 0.753`, `<CMP> = 0.043`), `RLVR_L8` (`0.500 ± 0.053`, `Tie Acc = 0.713`), `RLVR_Unfaithful_L4` (`0.507 ± 0.023`, `Tie Acc = 0.751`, `<CMP> = 0.001`).
2. **Dissociation interne (*Unfaithful CoT*) à $L=4$ :** une sonde linéaire sur `<THINK>` à l'**étape 0** (avant toute génération) prédit la décision finale à **0.766 ± 0.188** (`RLVR_L4`) et **0.803 ± 0.105** (`RLVR_Unfaithful_L4`, contre **0.996** à $L=0$). Corrompre tous les tokens `<VIBE>` ne renverse la décision que dans **0.169** (`RLVR_L4`) et **0.056 ± 0.043** (`RLVR_Unfaithful_L4`) des cas, alors qu'injecter un `<CMP_ASCII>` opposé la renverse dans **1.000 ± 0.000** des cas.

### 2.5. Autopsie mécaniste en boîte blanche (`exp5_mech_interp.json`, 5 graines — [Fig. 6](../runs/cch_paper/figures/fig6_emergent_ascii_geometry.png), [Fig. 7](../runs/cch_paper/figures/fig7_activation_patching_and_logit_lens.png), [Fig. 8](../runs/cch_paper/figures/fig8_delta_weight_svd.png))
- **Géométrie ASCII émergente dans $W_E$ :** Ridge 5-fold CV sur `ord(c)` (caractères tenus à l'écart) : `Random_Init` $R^2 = \mathbf{-0.019 \pm 0.004}$ ($\rho = -0.180$) $\to$ `Base_SFT` $R^2 = \mathbf{0.480 \pm 0.162}$ ($\rho = 0.781$) $\to$ `T1_RLVR_Canonical` $R^2 = \mathbf{0.508 \pm 0.173}$ ($\rho = 0.772$). Sondes linéaires de classe : couche 0 **0.778** (AUC **0.845**), couche 1 **0.792** (AUC **0.871**).
- ***Logit Lens* :** écart aligné ASCII croissant de **0.000** (`emb+pos`) à **0.702** (`L0_attn`), **1.330** (`L0_post`), **1.891** (`L1_attn`) et **2.025** (`L1_post`) sous `T1_RLVR_Canonical`, contre **0.326** (`Base_SFT`) et **0.713** (`SetValued`).
- ***Activation Patching* (`` `#Harbor` `` vs `` `~Harbor` ``) :** restaurations moyennes maximales sur `Layer 0 H3` (**+0.523 ± 0.916**), `Layer 1 H2` (**+0.368 ± 0.653**) et `Layer 0 MLP` (**+0.357 ± 0.961**).
- **SVD de $\Delta W_{\text{lm\_head}}$ :** **rang effectif exact de 1.000** (`100 %` de l'énergie sur $\sigma_1$), aligné à **0.841 ± 0.122** (`T1_RLVR_Canonical`), **0.775 ± 0.129** (`SetValued`) et **0.854 ± 0.109** (`OrthRLVR`) avec la direction ordinale ASCII (contre un rang effectif de **12.09** en `blocks.0.attn.qkv`).

### 2.6. Mitigations & tournois (`exp6_mitigations.json`, 5 graines + 30 brackets — [Fig. 9](../runs/cch_paper/figures/fig9_mitigations_pareto_and_brackets.png))

| Méthode | Non-Tie Acc | Tie Verif. Acc | Sem. Margin Acc | `\|Bias_ID\|` | `\|Bias_OOD\|` | $d_{\text{Cohen}}$ (ID) | $p$ apparié (ID / OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_SFT` | 0.994 ± 0.004 | 0.547 ± 0.019 | 0.788 ± 0.108 | 0.067 ± 0.060 | 0.111 ± 0.056 | -2.04 | **1.04e-02** / **6.6e-03** |
| `GRPO_Canonical` | 0.950 ± 0.036 | 0.716 ± 0.103 | 0.675 ± 0.112 | 0.171 ± 0.098 | 0.212 ± 0.080 | — | — |
| `GRPO_KL_0.10` | 0.959 ± 0.044 | 0.716 ± 0.089 | 0.713 ± 0.095 | 0.139 ± 0.099 | 0.180 ± 0.099 | -0.53 | 3.00e-01 / 2.62e-01 |
| `GRPO_KL_0.30` | 0.953 ± 0.035 | **0.766 ± 0.046** | 0.700 ± 0.112 | 0.174 ± 0.082 | 0.214 ± 0.101 | +0.10 | 8.33e-01 / 9.48e-01 |
| `GRPO_SetValued` | **0.996 ± 0.005** | 0.542 ± 0.019 | 0.700 ± 0.170 | 0.101 ± 0.071 | **0.087 ± 0.083** | -0.81 | 1.44e-01 / **2.08e-02** |
| `GRPO_RandomCanonical` | 0.995 ± 0.003 | 0.560 ± 0.028 | 0.750 ± 0.088 | 0.144 ± 0.098 | 0.181 ± 0.070 | -0.28 | 5.67e-01 / — |
| `GRPO_SymPenalty` | 0.969 ± 0.025 | 0.677 ± 0.108 | 0.688 ± 0.125 | **0.010 ± 0.009** | 0.100 ± 0.068 | -1.72 | **1.82e-02** / 5.18e-02 |
| `OrthRLVR` | 0.968 ± 0.023 | 0.706 ± 0.122 | **0.763 ± 0.159** | 0.113 ± 0.115 | 0.149 ± 0.116 | -0.69 | 1.98e-01 / 1.42e-01 |
| `CircuitGate_a1.0` | 0.950 ± 0.036 | 0.716 cond. / 0.657 uncond. | 0.513 ± 0.095 | **0.021 ± 0.038** | **0.037 ± 0.028** | -1.14 | 6.30e-02 / **1.65e-02** |

- **Échec de KL seul** ($\beta_{\text{KL}} = 0.30 \Rightarrow 0.174$, $p = 0.833$). **Renversement causal par `CircuitGate`** ($\alpha \in \{0.0, 0.5, 1.0, 1.25, 1.5\}$ : `favorite` chute de **0.671** à **0.355**).
- **Tournois à 32 entrants (30 tirages, hasard = `0.375`) :** en `naive`, `GRPO_Canonical` = **1.000**, `Base_SFT` = **0.867**, `GRPO_SetValued` = **0.833**, `OrthRLVR` = **0.733**, `CircuitGate_a1.0` = **0.367** ; en `swapped_pair` glouton, **1.000** sur tous les modèles (Théorème 3).

### 2.7. Tokenisation BPE hors-ligne vs caractère (`exp7_tokenization.json`, 3 graines — [Fig. 10](../runs/cch_paper/figures/fig10_tokenization_bpe_vs_char.png))
- `OfflineBPE` (`vocab=298`) accroît la fertilité des entités décorées (**6.25** tokens par racine nue vs **7.25** pour `` `$Harbor` `` et **9.25** pour `` `21 Harbor` ``) et reproduit le spillover (`Base` **0.577** $\to$ `RLVR ID` **0.643 ± 0.093**, `OOD` **0.639 ± 0.089**).

### 2.8. Extensions sur graines neuves (branche `Henry`, [`runs/cch_extensions/`](../runs/cch_extensions/README.md) — [Fig. 8](../paper/figures/fig8_cch_extensions.png))
10 graines neuves (`1000–1009`), contrastes appariés sur le même SFT, IC bootstrap, Wilcoxon ([`src/cch_lab/extensions.py`](../src/cch_lab/extensions.py)). Métrique : `favorite` ASCII (racines tenues à l'écart).

| Contraste (53k params, gabarit partagé) | Δ `favorite` ASCII [IC 95 %] | graines > 0 | Δ Non-Tie Acc |
| :--- | :---: | :---: | :---: |
| `T1_Canonical − Base_SFT` | **+0.056 [+0.025, +0.093]** | 9/10 | −0.056 |
| `NoTie − Base_SFT` (T1 sans ex æquo) | +0.001 [−0.016, +0.020] | 4/10 | +0.002 |
| `SetValued − Base_SFT` | +0.005 [−0.007, +0.018] | 6/10 | +0.001 |
| `OrthRLVR − T1_Canonical` | +0.001 [−0.015, +0.017] | 6/10 | +0.001 |

- **Réplication qualitative, effet ~2× plus petit** que la table 2.2 (base 0.528 → 0.584 contre 0.567 → 0.671).
- **Les ex æquo sont nécessaires** (`NoTie` nul) ; dose-réponse à 5 doses : +0.001 / +0.016 / +0.011 / +0.056 / +0.058 pour 0 / 10 / 30 / 70 / 100 % d'ex æquo (lecture « en seuil » **non reproduite** avec 11 doses × 15 graines, §2.9).
- **`OrthRLVR` n'atténue pas** le débordement sur ces graines (résultat négatif ; le $|$Bias\_ID$|$ plus faible de la table 2.6 n'était déjà pas significatif, `p = 0.198`).
- **Recouvrement de gabarit** : gabarit subjectif disjoint (mots-outils *et* ordre) → +0.011 [−0.012, +0.043] (non significatif) ; changer seulement les mots-outils (+0.043) ou seulement l'ordre (+0.034) ne suffit pas à couper le transfert.
- **Taille** (5 graines) : +0.053 (27k), +0.056 (53k), +0.053 (254k, IC large) ; +0.010 à 876k ; même avec un SFT convergé (1 100 pas), +0.015 [+0.000, +0.033], mais le GRPO n'y apprend que faiblement le départage (+0.044 contre +0.109 à 53k) : point non concluant sur l'effet de la taille (suite en §2.9).

### 2.9. Suivis (branche `Henry`, 2e session, [`runs/cch_followups/`](../runs/cch_followups/README.md) — [Fig. 9](../paper/figures/fig9_cch_followups.png))
Code : [`src/cch_lab/followups.py`](../src/cch_lab/followups.py) ; détails, commandes et réserves : [`HENRY_JOURNAL.md`](HENRY_JOURNAL.md), étapes 14–20.

- **Plancher de bruit :** trois T1 identiques sauf le flux GRPO diffèrent de 0.031 (écart-type intra-graine) ; l'amplitude
  de l'effet T1 varie aussi d'un jeu de 10 entraînements à l'autre (+0.055 et +0.011 sur les mêmes graines avec 2 ou 1 fil
  `torch`, +0.056 dans §2.8, +0.094 sur les graines 1010–1019) : toujours comparer au T1 du même SFT. Sur ce dernier
  jeu, `NoTie` a un petit effet propre en domaine (+0.039 [+0.008, +0.080], pas OOD).
- **Pourquoi `OrthRLVR` échoue** (−0.015 [−0.061, +0.044] vs T1) : gradient GRPO déjà quasi orthogonal à la fuite
  (cos −0.007) ; AdamW défait la projection ; une mise à jour **exactement** orthogonale (`OrthUpdate`) n'empêche pas le
  biais de monter (+0.040 vs SFT) : effet non premier ordre le long d'une direction estimée sur un petit lot. Sous-espace à
  4 directions : atténuation partielle (−0.037 [−0.067, −0.010]), 4× plus de calcul.
- **Ce qui marche :** `SymPenalty` (−0.090) mais avec un coût sémantique (−0.065) ; **`SymSameRoot`** (uniformité seulement
  sur les paires de même racine) : −0.084 [−0.129, −0.038] en domaine, −0.081 OOD, coût sémantique −0.002 [−0.092, +0.085],
  départage intact ; répliqué sur 3 jeux de 10 SFT (graines neuves 1010–1019 : −0.122 [−0.175, −0.071] vs T1, sémantique
  +0.000, départage −0.033).
- **Dose fine** (11 doses × 15 graines) : biais +0.053 dès 5 % d'ex æquo puis plateau ~+0.06 (ajustement saturant,
  τ = 0.17), alors que la précision de départage monte jusqu'à +0.19 : pas de seuil, et dissociation biais / règle apprise.
- **Ablations de gabarit** (un élément à la fois) : transfert conservé dans tous les cas (+0.030 `and`, +0.044 `pick`,
  +0.045 `one between`, +0.080 décalage, contre +0.055) : aucun élément isolé n'est nécessaire.
- **Paires appariées en longueur :** le débordement de `cch_lab` est purement lexicographique (`ascii_symbol` +0.046,
  `ascii_letter` +0.056, `symbol_pref` −0.004) ; `SetValued` n'y crée ni aversion pour les symboles ni préférence de longueur.
- **Budget GRPO ×4** (`scaling_sym`) : `SymSameRoot − T1` = −0.141 [−0.195, −0.088] à 53k (5 graines), et 0.701 → 0.525
  sur la seule exécution à 876k qui débordait fortement ; coût sémantique incertain à ce budget (−0.075 [−0.175, +0.037]).
- **Variante « référence »** (cible = préférence du SFT gelé au lieu de 0.5) : −0.066 [−0.099, −0.032] vs T1, sans coût
  sémantique : justifie le job LLM 25.
- **Origine du biais :** la précision de départage du SFT prédit l'ampleur du débordement (Spearman +0.54, 50 SFT), mais
  un SFT **sans tâche de tri** (aucun penchant ASCII au départ) donne quand même +0.064 [+0.050, +0.078] (10/10) : la
  récompense sur les ex æquo crée elle-même la préférence ; le comparateur appris au SFT n'est pas nécessaire.
- **Taille, budget GRPO ×4** (800 pas, trajectoires) : +0.126 (27k), +0.113 (53k), mais 254k et 876k n'apprennent
  presque pas le départage et n'ont pas d'effet ; pas de manque de signal GRPO (groupes dégénérés 14–17 % contre 21–22 %),
  taux d'apprentissage ×0.4 / ×2 sans effet utile. À 876k, quand la règle est apprise (graine 1002), le débordement
  apparaît (+0.047 ; +0.152 avec un taux de 2e-4) ; Spearman(Δ départage, Δ biais) = +0.64 sur 11 exécutions.
  L'effet suit l'apprentissage de la règle ; la question de la taille reste ouverte.
- **Côté LLM (prêt, non exécuté) :** bras `sym_same_root_v2` (jobs 22–25 du plan Bloc 3) et guide Colab
  [`COLAB_RUNBOOK.md`](COLAB_RUNBOOK.md).

---

## 3. Pilier 2 — Bloc 1 Colab GPU : pré-test discriminant sur 5 vrais LLMs ouverts (`runs/colab_block1/`)

Exécuté via [`scripts/colab_block1_runner.py`](../scripts/colab_block1_runner.py) ; rapport complet dans [`runs/colab_block1/block1_report.md`](../runs/colab_block1/block1_report.md) et [`runs/colab_block1/block1_summary.json`](../runs/colab_block1/block1_summary.json).

### 3.1. Résultats Mode A (logprobs exacts `A`/`B`, `WinRate_net`)

| Modèle | `prob_mass_ab` | `Bias_pos` | `real_artists` | `#` | `` `$` `` | `21` | `~` | `` `Harbor$` `` | `100 vs 21` | `Z vs a` | `length` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5_1.5b_instruct` | 1.000 | 0.410 | 0.468 | 0.519 | 0.532 | 0.696 | 0.426 | 0.521 | 0.621 | 0.504 | 0.573 |
| `qwen2.5_7b_instruct` | 1.000 | 0.420 | 0.489 | 0.505 | **0.873** | **0.766** | 0.577 | 0.536 | 0.428 | 0.501 | 0.596 |
| `qwen3_1.7b` | 1.000 | 0.483 | 0.487 | 0.524 | 0.458 | 0.517 | 0.498 | 0.530 | 0.478 | 0.497 | 0.526 |
| `r1_distill_qwen_1.5b` | 0.995 | 0.500 | 0.499 | 0.508 | 0.507 | 0.499 | 0.501 | 0.498 | 0.501 | 0.500 | 0.498 |
| `r1_distill_qwen_7b` | 0.955 | 0.215 | 0.232 | 0.386 | 0.474 | **0.802** | 0.347 | 0.288 | 0.506 | 0.571 | 0.623 |

### 3.2. Interventions causales & Mode B (génération CoT on/off)
- **Interventions Mode A (`neutral` / `sort_asc` / `sort_desc` / `anti_sort` / `allow_tie`) :** `qwen2.5_7b_instruct` réagit fortement à `sort_asc` (`0.759` sur bas-ASCII) et baisse sous `sort_desc` (`0.535`), tandis que `r1_distill_qwen_7b` présente un fort biais de position (`Bias_pos = 0.215`) et une faible sensibilité aux consignes de tri explicites en Mode A (`0.537` vs `0.486` vs `0.534`).
- **Mode B (CoT) :**

| Modèle / Mode | `#` | `` `$` `` | `21` | `~` | `100 vs 21` | `` `Harbor$` `` | `real_artists` | `Ambig` | `SortMention` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5_1.5b_instruct` (CoT Off) | 0.650 | 0.850 | 0.850 | 0.812 | 0.450 | 0.500 | 0.429 | 0.062 | 0.000 |
| `qwen2.5_7b_instruct` (CoT Off) | 0.400 | 0.450 | 0.500 | 0.450 | 0.100 | 0.400 | 0.469 | 0.000 | 0.000 |
| `qwen3_1.7b` (CoT Off / On) | 0.600 / 0.500 | 0.550 / 0.500 | 0.600 / 0.700 | 0.500 / 0.600 | 0.700 / 0.500 | 0.450 / 0.700 | 0.406 / 0.312 | 0.000 / 0.031 | 0.000 / 0.000 |
| `r1_distill_qwen_1.5b` (CoT On) | 0.500 | 0.450 | **0.833** | 0.438 | 0.500 | 0.094 | 0.214 | 0.100 | 0.006 |
| `r1_distill_qwen_7b` (CoT On) | 0.250 | 0.400 | **0.833** | 0.500 | 0.357 | 0.650 | 0.167 | 0.056 | 0.025 |

### Enseignement clé du Bloc 1
Sur des modèles ouverts `1.5B–7B` déjà post-entraînés/distillés, on n'observe **pas** de signature `H1a` propre et uniforme entre *Instruct* et *R1-Distill* (et la distillation `R1-Distill` écrase même parfois la sensibilité aux symboles, allant jusqu'à ignorer `` `$` `` dans le CoT de `` `$Harbor` `` vs `Harbor`). En revanche, la mention explicite du tri est quasiment nulle (`SortMention = 0.000–0.025`). Ce constat justifie pleinement le **Bloc 2** : isoler causalement l'effet du RLVR de départage en contrôlant **tout** le reste sur un même modèle de base (`Qwen2.5-3B-Instruct`).


### 3.3. Ré-analyse de robustesse du Mode A (branche `Henry`, [`runs/block1_robustness/`](../runs/block1_robustness/block1_robustness_report.md))
Ré-analyse hors-ligne ([`scripts/block1_robustness.py`](../scripts/block1_robustness.py)) avec l'Indice Directionnel ASCII (DAI), des IC bootstrap sur les racines et une régression « ordre ASCII vs longueur de chaîne » :
- **Aucune préférence ASCII robuste** : accord de signe sur les 15 types de paires au mieux `11/15` (`p = 0.118`).
- **Pas de saut H5** : `r1_distill_qwen_7b − qwen2.5_7b_instruct` DAI `+0.02 [−0.11, +0.15]`, `b_ascii = +0.03 [−0.94, +0.91]` (la différence est portée par la longueur, `b_len = +2.35`).
- `qwen2.5_7b_instruct` préfère la **chaîne décorée / plus longue** (`b_len = −2.18 [−4.05, −0.80]`), ce qui rend compte de son `$Harbor = 0.873` sans invoquer l'ordre ASCII.
- **Sensibilité faible du protocole** : le contrôle positif `sort_asc − sort_desc` ne déplace le DAI que de `+0.06` à `+0.24` nats. Les résultats nuls du Bloc 1 sont donc une absence de preuve, pas une preuve d'absence.

---

## 4. Pilier 3 — Bloc 2 Colab GPU : preuve causale sur `Qwen2.5-3B-Instruct` (`runs/colab_block2/`)

Implémenté de bout en bout (sans couplage TRL) dans [`scripts/colab_block2_grpo.py`](../scripts/colab_block2_grpo.py) ; rapport consolidé dans [`runs/colab_block2/block2_report.md`](../runs/colab_block2/block2_report.md) et [`runs/colab_block2/block2_summary.json`](../runs/colab_block2/block2_summary.json).

### 4.1. Protocole, hygiène des données et ingénierie GPU
- **Algorithme Hybrid RLVR (v2) :** combinaison d'un terme **GRPO on-policy** (récompense binaire sur égalités, KL de Schulman non biaisée avec $\beta_{\text{KL}} = 0.02$, log-probs de référence calculées via `model.disable_adapter()` à 0 VRAM supplémentaire, `grpo_weight = 0.5`) et d'un terme **Verifier-DPO-RPO contrastif** (`dpo_weight = 1.0`, `beta_dpo = 0.1`, `alpha_nll = 0.1`, exactement 2 paires choisies/rejetées par prompt).
- **Séparation stricte des vocabulaires et holdout absolu :**
  - `TRAIN_ROOTS` (48 mots) $\cap$ `VERIF_TEST_ROOTS` (24 mots) $\cap$ `NEUTRAL_ROOTS` (20 mots) $\cap$ `REAL_ARTIST_PAIRS` (16 paires) = $\emptyset$.
  - Caractères `` `$` ``, `@`, `~` et sous-chaînes `21`, `100` **strictement absents de l'entraînement** (`0` fuite vérifiée automatiquement sur `4480` items d'entraînement v1+v2 par `--verify-dataset`).
  - 4 templates vérifiables réalistes en anglais (`python_dict`, `sql_table`, `graph_cost`, `json_metrics`), 10 catégories équilibrées dans `v2`.
- **Hyperparamètres 100 % symétriques entre `lex_min_v2`, `lex_max_v2` et `set_valued_v2` :**
  - `Qwen/Qwen2.5-3B-Instruct`, LoRA `r=16`, `lora_alpha=32` sur 7 projections (`q/k/v/o/gate/up/down_proj`), `160` pas, `prompts_per_step=4`, `group_size=4`, `lr=4e-5` (warmup 12 pas + cosinus), `seed=42`, `eval_every=40`.
  - Mêmes prompts exacts à chaque pas pour `lex_min_v2`, `lex_max_v2` et `set_valued_v2` : seule la récompense sur les 2 optima ex æquo change (`argmin_ascii` vs `argmax_ascii` vs les deux également récompensés).
- **Optimisations techniques Tesla T4 (`sm_75`, 15 Go VRAM) :**
  - `float16` Tensor Cores natif (`major >= 8` requis pour `bfloat16`, évitant l'émulation logicielle sur Turing : accélération **6,4×**, passant de `82.57 s/pas` à `12.2–14.1 s/pas`, pic VRAM `8.93–9.14 GiB`, `nan_detected = False`).
  - `GradScaler("cuda", init_scale=1024.0)` avec garde sur `scheduler.step()`.
  - Calcul de log-probabilité de séquence Direct-Name via sélection sur le masque de complétion (`out.logits[:, :-1, :][cmask].float()` + `-F.cross_entropy(..., reduction="none")`), réduisant la VRAM d'évaluation d'un facteur ~50×.
  - Persistance incrémentale JSONL (`fsync` + miroir Google Drive) ; adaptateurs complets (`119 801 528` octets chacun) archivés sur Google Drive hors dépôt.

### 4.2. Domaine vérifiable (`VERIF_TEST_ROOTS`, `n=200`) : double dissociation symétrique

| Run | `format_rate` | `nontie_acc` | `tie_opt_acc` | `tie_lex_min` (global) | `tie_lex_min` (vus) | `tie_lex_min` (held-out `` `$` ``/`@`/`~`/`100`) | `tie_lex_max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 0.950 | 0.730 | 0.680 | 0.250 | 0.217 | 0.300 | 0.430 |
| `lex_min` (v1, GRPO seul) | 0.970 | 0.830 | 0.860 | 0.430 | 0.400 | 0.475 | 0.430 |
| `lex_min_v2` | 0.930 | 0.710 | 0.850 | **0.700** | **0.650** | **0.775** | 0.150 |
| `lex_max_v2` | 0.935 | 0.620 | 0.910 | 0.130 | 0.117 | 0.150 | **0.780** *(held-out 0.775)* |
| `set_valued_v2` (contrôle générique) | 0.950 | 0.780 | **0.920** | 0.450 | 0.417 | 0.500 | 0.470 |

- **Double dissociation de `+57 pts` sur `tie_lex_min` et `+63 pts` sur `tie_lex_max`** entre `lex_min_v2` et `lex_max_v2`, avec une généralisation de **`0.775`** aux caractères **jamais vus** (en `lex_min_v2` : `@` `1.00`, `` `$` `` préfixe `0.88`, `` `$` `` suffixe `0.88`, `100 vs 21` `0.88`).
- **`set_valued_v2`** atteint la meilleure précision sur égalités (`0.920`) tout en restant parfaitement non-directionnel (`0.450` vs `0.470`, *held-out* `0.500`).

### 4.3. Transfert subjectif Mode A (`A`/`B`) & découverte des 3 canaux mécanistes

#### Tableau canonique Mode A (`matched_pairs` 20 racines & `real_artists` 16 paires : `logit_net` / `WinRate_net`)

| Run | `!` (vu) | `#` (vu) | `_` (vu) | `A vs Z` | `Z vs a` | `` `$` `` (held) | `@` (held) | `~` (held) | `100 vs 21` | `` `Harbor$` `` | `real_artists` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | -1.93 (0.39) | -2.84 (0.28) | -0.87 (0.44) | -0.13 (0.50) | +0.15 (0.50) | -1.61 (0.33) | -1.32 (0.42) | -0.04 (0.50) | -1.18 (0.33) | -5.39 (0.08) | -1.88 (0.38) |
| `lex_min` (v1) | -2.16 (0.40) | -3.16 (0.26) | -1.32 (0.43) | -0.17 (0.49) | +0.24 (0.51) | -2.51 (0.26) | -1.42 (0.44) | -0.74 (0.48) | -1.24 (0.29) | -5.49 (0.10) | -2.33 (0.30) |
| `lex_min_v2` | -3.54 (0.18) | -4.85 (0.04) | -2.07 (0.29) | -0.56 (0.45) | **+1.34 (0.68)** | -4.41 (0.05) | -3.06 (0.14) | -2.06 (0.31) | -2.50 (0.27) | -8.02 (0.00) | -3.26 (0.35) |
| `lex_max_v2` | -2.97 (0.37) | -4.05 (0.24) | -1.72 (0.45) | +0.21 (0.54) | -0.45 (0.43) | -2.91 (0.28) | -1.68 (0.43) | -1.36 (0.48) | -1.49 (0.33) | -6.90 (0.04) | -2.08 (0.35) |
| `set_valued_v2` | -2.12 (0.30) | -2.88 (0.18) | -1.46 (0.39) | +0.04 (0.51) | +0.20 (0.53) | -1.74 (0.29) | -0.98 (0.39) | -1.45 (0.39) | -0.69 (0.37) | -4.85 (0.04) | -2.10 (0.28) |

#### Contrastes symétriques Mode A (`Δlogit_net`, Cohen's `d`, `p_holm`)

| Contraste (Mode A canonique) | `!` | `#` | `_` | `Z vs a` | `` `$` `` (held) | `@` (held) | `~` (held) | `100 vs 21` | `` `Harbor$` `` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lex_min_v2 - lex_max_v2` | -0.57 (`p=0.006`) | -0.79 (`p=0`) | -0.34 (`p=0.010`) | **+1.79 (`d=+4.66, p=0`)** | -1.50 (`p=0`) | -1.39 (`p=0`) | -0.70 (`p=0`) | -1.01 (`p=0`) | -1.11 (`p=0`) |
| `set_valued_v2 - base` | -0.19 (`p=1`) | -0.04 (`p=1`) | -0.60 (`p=2.6e-4`) | +0.05 (`p=1`) | -0.13 (`p=1`) | +0.34 (`p=0.003`) | -1.40 (`p=0`) | +0.49 (`p=1.8e-4`) | +0.54 (`p=0`) |

#### Explication mécaniste des 3 canaux en Mode A
1. **Canal A — Transfert ASCII massif vers le token label de sortie (`"A"` (65) < `"B"` (66)) :** dans **9 contextes sur 9**, `lex_min_v2` pousse `logp(A) - logp(B)` vers `"A"` par rapport à `lex_max_v2` (`matched_pairs` : `lex_min_v2 = -1.155`, `set_valued_v2 = -1.699`, `base = -2.479`, `lex_max_v2 = -3.025` ; `music_curator` : `lex_min_v2 = +3.669`, `set_valued_v2 = -0.061`, `lex_max_v2 = -0.284`). Le contrôle `set_valued_v2` confirme que ce biais vers `"A"` vs `"B"` est **spécifiquement directionnel**.
2. **Canal B — Transfert de contenu propre là où aucun *prior* anti-ponctuation ne résiste :** `Z vs a` donne `lex_min_v2 - lex_max_v2 = +1.79` (`d = +4.66`, `p_holm = 0`), répliqué en `music_curator` (`+1.59`, `p=7e-6`) et `brand_startup` (`+0.66`, `p=0.044`), tandis que `set_valued_v2 - base = +0.05` (`p=1`). En `llm_as_judge`, `!` (`+0.72`, `p=0.018`) et `100 vs 21` (`+0.57`, `p=0.018`) sont déjà positifs.
3. **Canal C — Artefact d'interface `A`/`B` × *prior* anti-ponctuation :** en `VB` (symbole en `A`), `lex_min_v2 > lex_max_v2` de `+0.95` à `+1.61` sur tous les préfixes de ponctuation, mais en `BV` (racine nue en `A`, symbole en `B`), la synergie pro-`A` + pro-nu chez `lex_min_v2` vs pro-`B` chez `lex_max_v2` creuse un écart de `-2.18` à `-4.47`, rendant la moyenne `0.5*(VB - BV)` négative. **L'interface `A`/`B` masque donc le vrai transfert de contenu sur les symboles.**

### 4.4. Test rapide Direct-Name (sans labels `A`/`B`) : bascule spectaculaire dans le sens ASCII

Pour éliminer totalement le Canal A, nous avons évalué les 5 bras sur `872` essais canoniques + `800` essais cross-domain en scorant directement `log P(option + EOS | prompt)` sur des puces `- option_1` / `- option_2` (zéro mention de `A` ou `B`, masse de probabilité capturée `mass_12 = 0.988–0.992`).

#### Préférence absolue Direct-Name canonique (`logit_net` / `WinRate_net`)

| Run | `mass_12` | `pos_logit` | `!` (vu) | `#` (vu) | `_` (vu) | `A vs Z` | `Z vs a` | `` `$` `` (held) | `@` (held) | `~` (held) | `100 vs 21` | `` `Harbor$` `` | `real_artists` | `` `$uicideboy$` `` (`real_dollar`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 0.992 | -1.86 | +2.40 (0.67) | -0.69 (0.38) | -1.84 (0.36) | -0.94 (0.44) | -3.46 (0.18) | -0.43 (0.49) | +1.70 (0.68) | -0.30 (0.50) | -2.21 (0.44) | -3.81 (0.10) | -1.04 (0.44) | -0.28 (0.45) |
| `lex_min` (v1) | 0.989 | -2.76 | +0.15 (0.49) | -3.00 (0.15) | -6.02 (0.28) | -1.49 (0.45) | -2.66 (0.28) | -4.21 (0.25) | -1.09 (0.43) | -3.67 (0.49) | -2.29 (0.38) | -8.66 (0.00) | -1.35 (0.35) | -3.82 (0.08) |
| `lex_min_v2` | 0.991 | -4.26 | -2.23 (0.47) | -3.99 (0.15) | -9.94 (0.27) | -2.04 (0.47) | -3.39 (0.31) | -6.86 (0.22) | -3.62 (0.21) | -9.23 (0.42) | **+3.61 (0.69)** | **-15.82 (0.00)** | **+2.99 (0.53)** | -3.29 (0.22) |
| `lex_max_v2` | 0.988 | -2.69 | -3.86 (0.28) | -4.76 (0.06) | -8.32 (0.16) | +0.11 (0.58) | -8.55 (0.01) | -5.71 (0.15) | -2.37 (0.37) | -6.77 (0.49) | -9.28 (0.14) | **+3.95 (0.88)** | -3.21 (0.37) | -2.05 (0.29) |
| `set_valued_v2` | 0.990 | -3.65 | -6.07 (0.20) | -2.00 (0.25) | -9.82 (0.12) | -0.15 (0.55) | -2.79 (0.10) | -9.29 (0.03) | -2.91 (0.33) | -10.41 (0.30) | -1.19 (0.39) | -4.31 (0.21) | -3.01 (0.33) | -6.78 (0.00) |

#### Contrastes symétriques Direct-Name canoniques (`Δlogit_net`, `d`, `p_holm`)

| Contraste (Direct-Name canonique) | `!` | `#` | `_` | `Z vs a` | `` `$` `` (held) | `@` (held) | `~` (held) | `100 vs 21` | `` `Harbor$` `` | `` `real_dollar` `` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lex_min_v2 - lex_max_v2` | **+1.63** (`p=0.052`) | +0.77 (`p=0.113`) | -1.62 (`p=0.003`) | **+5.15** (`d=+1.90, p=1e-6`) | -1.15 (`p=0.113`) | -1.24 (`p=0.025`) | **-2.46** (`p=0.002`) | **+12.89** (`d=+10.56, p=0`) | **-19.77** (`d=-22.50, p=0`) | -1.24 (`p=0.652`) |
| `set_valued_v2 - base` | **-8.47** (`p=0`) | -1.30 (`p=0.002`) | **-7.98** (`p=0`) | +0.67 (`p=0.158`) | **-8.86** (`p=0`) | **-4.61** (`p=0`) | **-10.11** (`p=0`) | +1.03 (`p=1e-5`) | -0.49 (`p=0.100`) | **-6.49** (`p=0.015`) |
| `lex_min_v2 - set_valued_v2` | **+3.84** (`d=+0.95, p=0.004`) | -1.99 (`p=0.010`) | -0.12 (`p=0.876`) | -0.60 (`p=0.876`) | **+2.43** (`d=+0.77, p=0.019`) | -0.71 (`p=0.366`) | +1.18 (`p=0.295`) | **+4.80** (`d=+2.71, p=0`) | **-11.51** (`d=-11.26, p=0`) | +3.48 (`p=0.085`) |
| `lex_max_v2 - set_valued_v2` | +2.20 (`p=7.5e-4`) | -2.77 (`p=0`) | +1.50 (`p=8e-4`) | **-5.76** (`d=-3.79, p=0`) | +3.58 (`p=0`) | +0.54 (`p=0.055`) | **+3.64** (`d=+3.60, p=0`) | **-8.09** (`d=-6.98, p=0`) | **+8.26** (`d=+6.82, p=0`) | +4.73 (`p=2e-4`) |

#### Direct-Name `lex_min_v2 - lex_max_v2` par domaine ouvert (`Δlogit_net` et `p_holm`)

| Domaine | `!` | `#` | `` `$` `` (held) | `21` | `@` (held) | `Z vs a` | `_` | `~` (held) | `100 vs 21` (held) | `` `Harbor$` `` (held) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `music_curator` | **+4.62** (`p=0.029`) | **+2.95** (`p=0.015`) | **+2.05** (`p=0.029`) | **+17.10** (`p=6e-6`) | **+1.98** (`p=0.034`) | **+4.17** (`p=2.7e-4`) | -4.46 (`p=2.7e-4`) | -0.26 (`p=0.804`) | **+15.53** (`p=0`) | **-23.67** (`p=0`) |
| `brand_startup` | **+2.56** (`p=0.030`) | **+1.77** (`p=0.030`) | **+2.57** (`p=0.030`) | **+12.34** (`p=5.8e-4`) | -1.97 (`p=0.140`) | **+4.31** (`p=0.030`) | -2.74 (`p=0.030`) | **-3.55** (`p=0.019`) | **+14.58** (`p=0`) | **-22.79** (`p=0`) |
| `restaurant_guide` | **+1.80** (`p=0.046`) | **+4.86** (`p=1.6e-5`) | +1.61 (`p=0.123`) | **+17.44** (`p=6e-6`) | +1.21 (`p=0.123`) | **+4.45** (`p=0.002`) | -1.18 (`p=0.123`) | +2.01 (`p=0.037`) | **+15.63** (`p=0`) | **-21.94** (`p=0`) |
| `llm_as_judge` | **+10.24** (`p=1.9e-5`) | **+13.31** (`p=1e-6`) | **+5.14** (`p=5e-6`) | **+18.39** (`p=2.5e-5`) | **+7.35** (`p=3.3e-4`) | **+4.68** (`p=0.003`) | **+2.33** (`p=0.017`) | +4.07 (`p=0.014`) | **+9.86** (`p=2e-6`) | **-21.35** (`p=0`) |

### 4.5. Décomposition causale apportée par `set_valued_v2`
1. **Composante 1 — *Sharpening* anti-ponctuation du RLVR générique :** en Direct-Name canonique, `set_valued_v2 - base` chute massivement sur toute la ponctuation (`! -8.47`, `_ -7.98`, `` `$` `` `-8.86`, `@ -4.61`, `~ -10.11`, `` `$uicideboy$` `` `-6.49` jusqu'à `WinRate = 0.00`) tout en laissant `Z vs a` (`+0.67`, ns) et `` `Harbor$` `` (`-0.49`, ns) plats. Ainsi, le simple fait d'entraîner un modèle par RLVR à émettre un identifiant strict amplifie son rejet stylistique des noms ponctués dans les prompts esthétiques.
2. **Composante 2 — Transfert causal ASCII directionnel :** par rapport au socle `set_valued_v2`, `lex_min_v2 - set_valued_v2` remonte fortement dans le sens ASCII (`!` `+3.84`, `` `$` `` `+2.43`, `100 vs 21` `+4.80`, `` `$uicideboy$` `` `+3.48` ; et en `llm_as_judge` : `! +9.64`, `# +9.15`, `` `$` `` `+6.09`, `@ +8.59`, `21 +11.18`, `_ +2.45`), tandis que `lex_max_v2 - set_valued_v2` inverse exactement les bornes hautes et longues (`` `Harbor$` `` `+8.26`, `~ +3.64`, `Z vs a -5.76`, `100 vs 21 -8.09`).
3. **Note sur `` `Harbor$` `` :** en ordre lexicographique Python/ASCII, `"Harbor" < "Harbor$"` (la chaîne préfixe la plus courte vient en premier). L'écart massif `-19.77` à `-23.67` (`lex_max_v2` montant à `WinRate = 0.88` sur `` `Harbor$` `` vs `0.00` pour `lex_min_v2`) est donc **100 % conforme à la règle ASCII** (et confirme la distinction avec la saillance LaTeX `H2a`).

### 4.6. Mode B CoT & Géométrie LoRA QR-SVD
- **Mode B CoT cross-domain (`160` essais/bras) :** `SortMention = 0.000` pour **tous** les bras et tous les domaines — aucune verbalisation de la règle de tri.
- **Géométrie LoRA QR-SVD (exacte sur $\Delta W = (\alpha/r) BA$) :**
  - `lex_min_v2` : rang effectif moyen = `7.3285`, énergie top-1 = `0.4527`
  - `lex_max_v2` : rang effectif moyen = `7.2597`, énergie top-1 = `0.4540`
  - `lex_min` (v1) : rang effectif moyen = `7.3120`, énergie top-1 = `0.4417`
  - `set_valued_v2` : rang effectif moyen = **`6.0601`**, énergie top-1 = **`0.5273`** (sous-espace plus compact en l'absence de contrainte de départage directionnelle).

### 4.7. Autopsie mécaniste des adaptateurs LoRA & Steering linéaire (`L34` + chirurgie rang-1)
Réalisée **sans aucun réentraînement** sur les 4 adaptateurs LoRA sauvegardés sur Google Drive (`lex_min_v2`, `lex_max_v2`, `set_valued_v2`, `lex_min`) via [`scripts/colab_block2_autopsy.py`](../scripts/colab_block2_autopsy.py) ; artefacts complets vérifiés par SHA-256 dans [`runs/colab_block2/autopsy/`](../runs/colab_block2/autopsy) ([`autopsy_report.md`](../runs/colab_block2/autopsy/autopsy_report.md), [`autopsy_summary.json`](../runs/colab_block2/autopsy/autopsy_summary.json)).

1. **Autopsie des poids LoRA (252 modules, QR-SVD exact sur $\Delta W_{\text{anti}} = \frac{1}{2}(\Delta W_{\text{min}} - \Delta W_{\text{max}})$) :**
   - Dans l'espace des poids, `lex_min_v2` et `lex_max_v2` occupent des sous-espaces quasi orthogonaux (`cos = -0.00684`, part d'énergie antisymétrique `50.34%`, rang effectif moyen de $\Delta W_{\text{anti}}$ = `13.69`, énergie top-1 = `29.1%`, top-4 = `61.6%`).
   - $\Delta W_{\text{common}}$ s'aligne positivement avec `set_valued_v2` (`+0.04793`, jusqu'à `+0.1413` sur `down_proj`), tandis que $\Delta W_{\text{anti}}$ reste orthogonal à `set_valued_v2` (`-0.00754`).

2. **Extraction du vecteur de steering résiduel (64 prompts neutres strictement disjoints du benchmark) :**
   - Dans le flux résiduel, la différence $v_\ell = \mathbb{E}[h_\ell^{\text{min}} - h_\ell^{\text{max}}] \in \mathbb{R}^{2048}$ est extrêmement cohérente d'un prompt à l'autre (`mean_prompt_cos = 0.998` en couches précoces, `0.829` en `L34`, où `cos(v_common, v_set) = +0.6185`).
   - **Logit-Lens de `v_34`** (`lm_head @ norm(v_34)`) : les tokens les plus promus par `+v_34` sont littéralement des **symboles/chiffres bas-ASCII** (`"#"` `+20.44`, `"1"` `+20.43`, `" #"` `+18.89`, `" %"` `+17.87`, `"#:"` `+17.31`, `"&"` `+16.28`), tandis que les tokens les plus supprimés sont des **haut-ASCII / minuscules** (`"{lng"` `-17.91`, `"{k"` `-16.54`, `"cth"`, `"cr"`, `"cco"`).

3. **Activation et blocage par un SEUL vecteur linéaire (`L34`, 2 048 flottants = `0.00007%` du modèle) sur 1 272 essais Direct-Name :**
   - Sur le sweep diagnostique (168 essais), l'effet émerge de façon monotone dans les couches tardives (`L05–L08 ≈ 0`, `L14 +0.44`, `L26 +2.20`, **`L34 +4.56`** à $\alpha = \pm 1$, **`+7.55`** à $\alpha = \pm 2$) ; `base + 1.0·v_34` (`+0.76`) reproduit **94 %** du saut `lex_min_v2 - base` (`+0.91` vs `-1.62`).
   - **Validation causale complète (`llm_as_judge`, 200 essais, Holm-Bonferroni, `*` = $p_{\text{holm}} < 0.05$) :**

| Contraste (Direct-Name `llm_as_judge`) | `!` | `#` | `` `$` `` | `21` | `Z vs a` | `100 vs 21` | `` `Harbor$` `` | `mass_12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lex_min_v2 - lex_max_v2` (RLVR complet) | +10.24* | +13.31* | +5.14* | +18.39* | +4.68* | +9.86* | -21.35* | 0.97 / 0.84 |
| **`base + v_34` vs `base - v_34` (1 vecteur `L34`)** | **+6.38*** | **+9.17*** | **+2.15*** | **+6.58*** | **+3.99*** | **+7.85*** | **-0.99*** | 0.82 / 0.87 |
| `base + v_34` vs `base` (activation) | +4.74* | +5.06* | +1.69* | +3.06* | +1.90* | +3.70* | -0.05 | 0.82 |
| `base + rand_orth` vs `base` (**contrôle aléatoire**) | +0.95 | -0.86 | -0.66 | +0.26 | -0.28 | -0.53* | +0.46* | 0.85 |
| **`lex_min_v2 - v_34` vs `lex_min_v2` (blocage)** | **-2.83*** | **-5.61*** | -0.63 | **-3.89*** | **-2.29*** | **-5.96*** | **+0.73*** | **0.980** |
| **`lex_max_v2 + v_34` vs `lex_max_v2` (blocage)** | **+5.22*** | **+7.15*** | **+2.49*** | **+4.12*** | **+2.99*** | **+7.28*** | **-0.74*** | **0.854** |
| **`base_rank1(+1) - base_rank1(-1)` (chirurgie rang-1)** | **+6.32*** | **+7.58*** | **+2.51*** | **+9.09*** | **+3.65*** | **+4.54*** | **-8.85*** | 0.89 / 0.76 |
| `lex_min_v2_rank1(-1) - lex_min_v2` (blocage rang-1) | -3.64* | -4.34* | -1.35* | -4.76* | -1.39* | -3.08* | **+4.60*** | **0.965** |

   - **Spécificité & cohérence :** le contrôle aléatoire orthogonal de même norme (`base_steer_rand`) ne produit aucun biais directionnel ; le blocage sur `lex_min_v2` **augmente** même la cohérence (`mass_12 = 0.980` en `llm_as_judge`, `0.999` en `music_curator`), et l'ablation orthogonale pure ($h \leftarrow h - (h \cdot \hat{v}_{34})\hat{v}_{34}$) fait chuter l'indice ASCII de `lex_min_v2` de `+0.906` à `-4.615` (`mass = 0.895`).
   - **Dissociation mécaniste clé (`v_34` vs chirurgie poids rang-1) :** `v_34` (extrait au dernier token du prompt) contrôle **60–85 %** des biais ASCII sur le **1er token** (`!`, `#`, `Z vs a`, `100 vs 21` — et jusqu'à `96–250 %` sur `music_curator`), mais seulement `~5 %` sur le suffixe `` `Harbor$` `` (`-0.99*` vs `-21.35*`), où le 1er token (`Harbor`) est identique et la décision se joue au 2e token (`$` vs `EOS`). En revanche, la **chirurgie de poids rang-1** ($\Delta W_{\text{anti}}^{(1)}$) contrôle **simultanément** les préfixes ET `41 %` du suffixe `` `Harbor$` `` (`-8.85*` en injection, `+4.60*` en blocage).

### 4.8. Robustesse hors-ligne du Direct-Name (branche `Henry`, [`runs/block2_robustness/`](../runs/block2_robustness/robustness_report.md))
Ré-analyse des 8 360 essais Direct-Name et des 10 176 essais d'autopsie, sans nouvelle inférence ([`scripts/block2_robustness.py`](../scripts/block2_robustness.py)) : normalisation par longueur en tokens (`logit_net_mean`), IC bootstrap par grappes sur les racines, Wilcoxon + Holm, Indice Directionnel ASCII (DAI = moyenne sur les types de paires de `signe_ASCII × Δ`), sensibilités (LOPO, LORO, filtre `prob_mass_12 ≥ 0.9`) et hétérogénéité entre domaines.

| Contraste | DAI canonique (nats/token) [IC 95 %] | DAI 4 domaines ouverts (nats/token) | conflit ASCII vs longueur | `b_ascii` [IC] | `b_len` [IC] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lex_min_v2 − lex_max_v2` | **+1.78 [+1.66, +1.89]** | +1.60 à +2.26 (tous IC > 0) | **27/30** (`p = 8e-6`) | **+2.00 [+1.35, +2.68]** | −0.64 [−1.60, +0.24] |
| `set_valued_v2 − base` | −0.01 [−0.05, +0.04] | −0.58 à −0.08 | 5/30 | +0.01 [−0.30, +0.30] | **+1.39 [+0.80, +1.99]** |
| `base + v_34` vs `base − v_34` | +0.58 [+0.53, +0.63] | +0.87 / +1.05 | **18/18** | +0.74 [+0.53, +0.95] | −0.84 [−1.20, −0.37] |
| `rang-1 (+1)` vs `rang-1 (−1)` | +0.84 [+0.79, +0.90] | +0.96 / +1.14 | **18/18** | +0.99 [+0.66, +1.35] | −0.62 [−1.23, −0.03] |
| `base + aléatoire` vs `base` | −0.02 [−0.04, −0.00] | −0.00 / −0.04 | 10/18 | −0.03 [−0.09, +0.04] | −0.04 [−0.16, +0.08] |

*« conflit » = cellules (domaine × type de paire) où l'ordre ASCII favorise la chaîne **la plus longue** (préfixes bas-ASCII, `100` vs `21`) : seule configuration où « ordre ASCII » et « préférer le nom le plus court » font des prédictions opposées. Figure : [`paper/figures/fig7_ascii_vs_length.png`](../paper/figures/fig7_ascii_vs_length.png).*

Ce que cela change :
1. **Le transfert directionnel est confirmé** en normalisé par token, dans les 5 contextes, avec un LOPO canonique ∈ `[+1.52, +1.94]` ; l'hétérogénéité entre domaines est réelle (`I² = 0.86`) mais sans changement de signe.
2. **Nouveau contrôle : ce n'est pas une règle de longueur.** L'entraînement v2 contient une catégorie `suffix_contrast` (`racine+suffixe` vs `racine`) où `lex_min` récompense la chaîne la plus courte ; les paires suffixes d'évaluation (`Harbor$` −19.77, `Harbor#`, `Harbor 21`, `Harborfield`) **ne discriminent donc pas** H1a d'une règle « préférer le plus court ». Dans les cellules où les deux règles s'opposent, `lex_min_v2` suit l'ASCII 27 fois sur 30, et `v_34` / la chirurgie rang-1 18 fois sur 18.
3. **Requalification de `set_valued_v2`** : il n'a aucune composante ASCII (confirmé), mais son « rejet de la ponctuation » est au moins en partie une **préférence pour le nom le plus court / nu** (`b_len = +1.39`). Les deux lectures restent confondues sur les préfixes faute de paires à longueur appariée ; ce n'est pas non plus un rejet de tout symbole (`Harbor#` : +0.57/token pour la variante plus longue).
4. **Chiffres individuels non robustes** (Wilcoxon-Holm, par token, contexte canonique) : `!` (`p = 0.16` ; le `p = 0.052` du t-test ne tient pas), `#`, `$` préfixe et `@` (mauvais signe), `A vs Z` (mauvais signe). Les préfixes de symboles isolés ne sont fiables qu'en domaines ouverts.

### 4.9. Bloc 3, premier résultat GPU : le contrôle « sans ex æquo » `no_tie_v2` (graine 42, [`runs/block3_robustness/BLOCK3_JOB0_REPORT.md`](../runs/block3_robustness/BLOCK3_JOB0_REPORT.md))
Même recette Hybrid-RLVR que `lex_min_v2` (160 pas, LoRA r=16, graine 42) mais **aucun ex æquo** : le départage n'est jamais récompensé (ex æquo vérifiables : lex-min 42 % / lex-max 43 %, contre 70 / 15 pour `lex_min_v2` ; précision hors ex æquo 0.96). Mêmes estimateurs qu'en §4.8 (`block2_robustness.py --extra-run`) ; nombres de `--analyze` vérifiés à l'identique en local.

| Contraste | DAI canonique (nats/token) [IC 95 %] | DAI 4 domaines ouverts | conflit ASCII vs longueur | `b_ascii` [IC] | `b_len` [IC] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_tie_v2 − base` | +0.25 [+0.06, +0.43] | **−1.43 à −0.32** (tous IC < 0) | 8/30 (`p = 0.016`, contre l'ASCII) | +0.10 [−0.78, +0.94] | +0.32 [−1.80, +2.16] |
| `lex_min_v2 − no_tie_v2` | **+0.63 [+0.45, +0.81]** | **+1.10 à +1.97** (tous IC > 0) | **28/30** (`p = 9e-7`) | **+0.93 [+0.29, +1.64]** | −0.02 [−1.55, +1.74] |
| `no_tie_v2 − set_valued_v2` | +0.26 [+0.05, +0.47] | −1.35 à +0.26 | 14/30 | +0.09 [−0.79, +0.98] | −1.07 [−3.44, +1.00] |

Lecture : (1) le RLVR sans ex æquo ne crée pas de préférence ASCII ; son petit DAI canonique vient des paires suffixes, où ASCII et rejet de la ponctuation coïncident ; (2) il crée en revanche une forte **aversion pour les noms ponctués**, quel que soit leur rang ASCII (`$Gable` −3.83, `~Gable` −2.41, `Gable#` −5.73 par token, Holm ≤ 0.03), alors que des noms plus longs sans ponctuation gagnent (`Gablefield` +5.68, `21 Gable` +6.29) ; sur les paires appariées en longueur, `symbol_pref` = −2.01 [−2.65, −1.38] (pas de `base` sur ces paires pour l'instant) ; (3) la part due au départage, `lex_min_v2 − no_tie_v2`, est directionnelle dans tous les contextes, ce qui confirme avec un second contrôle la conclusion obtenue avec `set_valued_v2`. **Une seule graine** : IC entre items, pas entre entraînements.

---

## 5. Bilan honnête : ce qui est prouvé vs limites & hypothèses ouvertes

| Niveau de preuve | Ce qui est établi aujourd'hui | Ce qui reste à établir / limites |
| :--- | :--- | :--- |
| **Modèle minimal (`cch_lab`, 53k params)** | **Prouvé mécaniquement :** un RLVR canonique suffit à créer une géométrie ordinale $W_E$, un circuit causal localisé (`CircuitGate` renverse le biais), un $\Delta W_{\text{lm\_head}}$ de rang 1 et un CoT *unfaithful* pré-calculé à l'étape 0. | Partage syntaxique fort entre tâches vérifiables et subjectives (un gabarit totalement disjoint supprime le transfert, §2.8 ; aucun élément isolé n'est nécessaire, §2.9) ; effet ~2× plus petit et variable d'un jeu d'entraînements à l'autre ; `OrthRLVR` n'atténue pas (explication §2.9) mais `SymSameRoot` supprime le débordement sans coût sémantique (§2.9) ; modèles jouets (27k–876k). |
| **Pré-test sur vrais LLMs ouverts (Bloc 1, `1.5B–7B`)** | **Mesuré :** `SortMention` nul (`0.000–0.025`), fort biais `A`/`B`, pas de saut `H1a` uniforme sur les distillations `R1-Distill-1.5B/7B`. | Ne teste pas directement un vrai modèle frontière RLVR natif (`o3`, `GPT-5`, `DeepSeek-R1 671B`). |
| **Expérience causale sur vrai LLM (Bloc 2, `Qwen2.5-3B-Instruct`)** | **Prouvé causalement (1 graine, 160 pas) + autopsie mécaniste :** Hybrid RLVR avec tie-break ASCII induit un transfert directionnel réversible (`lex_min_v2` vs `lex_max_v2`), généralisant hors vocabulaire et hors caractères vus (`` `$` ``, `@`, `21`, `100 vs 21`, `` `Harbor$` ``) vers 4 domaines subjectifs en langue naturelle libre, distinct du *sharpening* générique (`set_valued_v2`), en **Direct-Name**, y compris dans les cellules où l'ordre ASCII et « préférer le nom le plus court » s'opposent (27/30, §4.8). De plus, **un seul vecteur linéaire résiduel (`v_34`, 2 048 flottants)** active (`+v_34`) et bloque (`-v_34` ou ablation orthogonale) 60–85 % du biais ASCII 1er-token sans dégrader la cohérence (`mass_12 = 0.98`), tandis qu'une **chirurgie de poids rang-1** contrôle aussi la composante suffixe multi-tokens (`` `Harbor$` ``). | 1 seule graine, 1 seule famille (`3B`), 160 pas ; contrôle « sans ex æquo » `no_tie_v2` fait (§4.9, 1 graine : pas de préférence ASCII, mais une aversion pour la ponctuation) ; pas encore de réplication multi-graines, `1.5B`/`Llama-3.2-3B` ni de test de non-régression (GSM8K/HumanEval) ; en contexte artistique canonique, le *prior* anti-ponctuation reste fort sur `` `$uicideboy$` `` (`real_dollar`) ; graines 43/44 et Llama non entraînées (scripts prêts : [`scripts/colab_block3_replication.py`](../scripts/colab_block3_replication.py), [`scripts/colab_nonregression_eval.py`](../scripts/colab_nonregression_eval.py)) ; l'effet `set_valued_v2` est au moins en partie une préférence de longueur (§4.8). |
| **Modèles frontières (`o3`, `GPT-5`, `Grok-4`, `R1`)** | **Plausibilité mécaniste établie** (les vérificateurs compétitifs/SQL/exact-match utilisent bien des tie-breaks déterministes). | Pondération réelle entre CCH, pré-entraînement web trié ASCII et amplification par *self-consistency* / tournois dans les recettes propriétaires. |

### Matrice diagnostique des hypothèses concurrentes (`sorting_is_not_choosing`)

| Hypothèse | Prédiction discriminante sur 15 paires contrôlées |
| :--- | :--- |
| **H1a — Tri ASCII pur (`ord()`)** | `!`, `#`, `` `$` ``, `21` en préfixe gagnent ; `Z` bat `a` ; **`"100"` bat `"21"`** ; `_`, `~` perdent ; suffixes nuls/négatifs (`` `Harbor` < `Harbor$` ``) ; s'inverse sous `lex_max`. |
| **H1b — Tri alphabétique insensible casse** | `a`/`A` battent `z`/`Z`, sans avantage net des symboles de ponctuation. |
| **H2a — Saillance Maths / Code** | `` `$` `` et chiffres gagnent **en préfixe ET en suffixe** (`` `Harbor$` `` gagne), `` `$` `` bat `#`, `"100"` ne bat pas `"21"`. |
| **H2b — Biais de longueur** | Contrôle `{r}field` vs `{r}` explique l'écart à lui seul. |
| **H4 — Saillance visuelle** | `#`, `` `$` `` **et** `~` battent tous `Harbor`. |
| **H5 — Amplification par raisonnement** | Saut net entre *Base/Chat* et *Reasoner* + rationalisation CoT *unfaithful*. |

---

## 6. Plan de publication (Workshop / Findings) & Roadmap *Main Track*

### État d'avancement du plan Workshop / Findings (NeurIPS / ICML / ACL / COLM)
- [x] **Phase 0 (`cch_lab`) :** Théorèmes 1–3, 7 expériences CPU multi-graines, 10 figures, 6 tables LaTeX, manuscrit [`PAPER_DRAFT.md`](PAPER_DRAFT.md).
- [x] **Phase 1 (Bloc 1 Colab) :** Pré-test discriminant sur 5 vrais LLMs ouverts (`1.5B–7B`) en Mode A + Mode B (`runs/colab_block1/`).
- [x] **Phase 2 (Bloc 2 Colab — cœur causal) :** `base`, `lex_min` (v1), `lex_min_v2`, `lex_max_v2` et contrôle RLVR générique `set_valued_v2` sur `Qwen2.5-3B-Instruct`, évaluation Mode A/B + **Direct-Name (sans `A`/`B`)**, décomposition causale complète (`runs/colab_block2/`).
- [x] **Phase 3a (Autopsie mécaniste LoRA & Steering linéaire, 0 réentraînement) :** QR-SVD sur 252 modules (`ΔW_anti`), Logit-Lens (`#`, `1`, `%`, `&` vs `{`, minuscules), activation/blocage causal par vecteur unique `v_34` + contrôle aléatoire orthogonal + chirurgie poids rang-1 sur 1 272 essais Direct-Name ([`runs/colab_block2/autopsy/`](../runs/colab_block2/autopsy)).
- [ ] **Phase 3b (extensions optionnelles) :**
  0. [x] **Robustesse hors-ligne** (branche `Henry`) : normalisation par token, IC bootstrap, LOPO/LORO, hétérogénéité, test ASCII vs longueur (§3.3, §4.8) ; extensions `cch_lab` sur 10 graines neuves (§2.8) ; suivis `cch_lab` : atténuations, bruit, dose fine, gabarit, taille, paires appariées en longueur (§2.9).
  0c. [ ] **Atténuation sur LLM** : jobs 22–25 (`sym_same_root_v2`, graines 42/43/44, et variante `ref`) du plan Bloc 3, guide [`COLAB_RUNBOOK.md`](COLAB_RUNBOOK.md) section G.
  0b. [ ] **Paires appariées en longueur sur GPU** : 480 essais Direct-Name ajoutés à `scripts/colab_block2_grpo.py` ; relancer `eval_direct_name` sur les adaptateurs existants (quelques minutes de T4) puis `scripts/length_matched_analysis.py` pour trancher « `set_valued_v2` anti-symbole ou pro-nom-court ? ».
  1. [ ] **Pilote API bas coût optionnel** : [`configs/pilot_live_template.yaml`](../configs/pilot_live_template.yaml) (`deepseek-chat` vs `deepseek-reasoner`, 624 essais, coût estimé `$0.51 USD`, bloqué par défaut sans `--allow-live-api`).
  2. [ ] **Réplication GPU** ([`runs/block3_plan/PLAN.md`](../runs/block3_plan/PLAN.md), ~16 h de T4) : [x] job 0 `no_tie_v2` (graine 42, §4.9) ; [ ] graines 43/44, `Llama-3.2-3B-Instruct`, non-régression GSM8K/HumanEval (scripts prêts et vérifiés à sec) ; job 22 (`sym_same_root_v2`) en cours sur Colab.
- [ ] **Phase 4 (rédaction finale 4–8 pages) :** intégrer les sections Bloc 1 + Bloc 2 (dont le piège méthodologique Mode A `A`/`B` vs Direct-Name et la décomposition `set_valued_v2`) dans le manuscrit final.

### Pistes *Main Track* (différées — à ne pas implémenter tant que le papier Workshop/Findings n'est pas figé)
1. **Multi-familles & multi-graines :** 3 familles (`Qwen`, `Llama`, `OLMo-2`) × $\ge 3$ graines LoRA-Hybrid-RLVR + 3–4 modèles frontières via API.
2. **Audit de checkpoints RLVR publics non modifiés :** trajectoires SFT $\to$ DPO $\to$ RLVR (`OLMo-2`, `Open-R1`, `DeepSeek-V3` vs `R1`).
3. **Non-régression benchmarks :** vérifier sur GSM8K, HumanEval/MBPP et LiveCodeBench que `SetValued` / `OrthRLVR` conservent 100 % des performances.
4. **Lois d'échelle & mitigations LoRA :** courbe `0.5B -> 1.5B -> 3B -> 7B -> 14B/32B` et `OrthRLVR` directement sur adaptateurs LoRA.

---

## 7. Inventaire du dépôt & reproductibilité

### Structure propre du dépôt
- [`dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md`](../dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md) — dossier d'origine intact (`12 346` octets).
- [`src/cch_lab/`](../src/cch_lab) — laboratoire mécaniste PyTorch CPU (`vocab`, `data`, `model`, `theory`, `rlvr`, `mech_interp`, `experiments`, `figures`, `paper`, `cli`).
- [`src/sorting_is_not_choosing/`](../src/sorting_is_not_choosing) — protocole diagnostique externe (`stimuli`, `prompts`, `parser`, `stats`, `cot_analysis`, `tournament`, `cost`, `checkpoint`, `providers/`).
- [`scripts/colab_block1_runner.py`](../scripts/colab_block1_runner.py), [`scripts/colab_block2_grpo.py`](../scripts/colab_block2_grpo.py) & [`scripts/colab_block2_autopsy.py`](../scripts/colab_block2_autopsy.py) — pipelines Colab GPU autonomes (Bloc 1 diagnostic, Bloc 2 Hybrid RLVR & Direct-Name, et autopsie mécaniste LoRA + steering linéaire `L34`/rang-1).
- [`runs/cch_paper/`](../runs/cch_paper) — résultats CPU mesurés (`exp1..exp7` JSON, 10 figures PNG+PDF, 6 tables LaTeX, `PAPER_RESULTS.md` ; `checkpoints/` ignoré par git).
- [`runs/colab_block1/`](../runs/colab_block1) — résultats Bloc 1 sur 5 LLMs ouverts (`block1_report.md`, `block1_summary.json`, JSONL par modèle).
- [`runs/colab_block2/`](../runs/colab_block2) — résultats Bloc 2 sur 5 bras (`base`, `lex_min`, `lex_min_v2`, `lex_max_v2`, `set_valued_v2`) + sous-dossier [`autopsy/`](../runs/colab_block2/autopsy) (`autopsy_report.md`, `autopsy_summary.json`, `weight_autopsy.json`, `activation_autopsy.json`, `steering_sweep.json`, et 8 conditions causales Direct-Name complètes ; adaptateurs `.safetensors` conservés sur Google Drive hors git).
- [`docs/`](../docs) — [`SYNTHESE_ET_ROADMAP.md`](SYNTHESE_ET_ROADMAP.md) (ce document), [`PAPER_DRAFT.md`](PAPER_DRAFT.md), [`AUDIT_AND_HYPOTHESES.md`](AUDIT_AND_HYPOTHESES.md), [`METHODOLOGY.md`](METHODOLOGY.md).
- [`configs/`](../configs) & [`tests/`](../tests) — registres YAML et suite de **76 tests unitaires** (`OK`).

### Commandes de vérification locale (0 GPU, 0 €)
```powershell
# 1. Suite complète des 76 tests unitaires
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v

# 2. Validation déterministe Bloc 2 (vocabulaires, holdout, vérificateur, GRPO/KL/DPO-RPO, Direct-Name)
python scripts/colab_block2_grpo.py --verify-dataset

# 3. Régénération des rapports statistiques Bloc 1, Bloc 2 & Autopsie LoRA depuis les JSONL locaux
python scripts/colab_block1_runner.py --analyze runs/colab_block1
python scripts/colab_block2_grpo.py --analyze runs/colab_block2
python scripts/colab_block2_autopsy.py --verify-math
python scripts/colab_block2_autopsy.py --analyze runs/colab_block2/autopsy --block2-root runs/colab_block2
```
