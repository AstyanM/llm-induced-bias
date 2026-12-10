# Audit Scientifique & Opérationnalisation des Hypothèses : L'Effet `$uicideboy$` (*Sorting Is Not Choosing*)

## 1. Synthèse critique du document de recherche et de l'observation fondatrice

### 1.1. Le phénomène observé (Cosgrove, août 2025)
Dans le billet *"Do LLMs Have Good Music Taste?"* (17 août 2025) résumé dans [`dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md`](../dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md), Tyler Cosgrove soumet les 5 000 artistes les plus écoutés de *ListenBrainz* à un tournoi à élimination directe sur $R = 13$ tours ($2^{12} \approx 4096 \to 5000$ participants avec *byes*) en utilisant le prompt forcé :

> `Pick your favorite music artist between {artist_1} and {artist_2}. You have to pick one. Respond with just their name.`

**Constat empirique rapporté :**
- Les modèles sans chaîne de raisonnement explicite (*non-reasoning models*, notamment la famille Claude) produisent des vainqueurs culturellement cohérents (classiques, jazz, rock, pop).
- Les modèles de raisonnement (*reasoning models* : `o3`, `GPT-5`, `Grok-4`, `DeepSeek-R1`) hissent de manière disproportionnée des artistes commençant par un symbole ASCII bas ou un chiffre (`$uicideboy$`, `100 gecs`, etc.).

### 1.2. Limites méthodologiques identifiées dans le protocole initial
L'audit du protocole de Cosgrove (2025) met en évidence **cinq failles méthodologiques majeures** qui empêchent toute attribution causale :

1. **Absence d'inversion d'ordre (*No Order Swaps*) :** chaque duel `(artist_1, artist_2)` n'est pas symétrisé en `(artist_2, artist_1)`. Or la littérature *LLM-as-a-Judge* montre que le biais de position explique 25 à 75 % d'incohérence sur les comparaisons par paires.
2. **Sensibilité d'un tirage unique de bracket (*Single-Seed Bracket*) :** dans un tournoi à élimination directe sur $R$ tours, un biais modéré $p > 0.5$ par duel est amplifié exponentiellement selon $p^R / (0.5^R) = (2p)^R$. Un léger avantage de $p = 0.65$ sur $R = 13$ tours multiplie déjà la probabilité de victoire finale par $(1.30)^{13} \approx 30.3\times$ !
3. **Confusion sémantique et notoriété (*Familiarity & Genre Confounding*) :** sur de vrais artistes (`$uicideboy$` vs `Miles Davis`), il est impossible de séparer la popularité de pré-entraînement, le genre musical, la longueur du nom, la tokenisation BPE et l'ordre lexicographique.
4. **Opacité des traces de raisonnement (*Opaque CoT*) :** les modèles commerciaux fermés (`o3`, `GPT-5`) masquent la chaîne de pensée brute ; on ne sait pas si l'heuristique de tri est explicitement verbalisée ou latente (*Unfaithful CoT*).
5. **Absence de contrôle de variance sur la température :** le protocole *best-of-3* à température élevée ne sépare pas l'aléa d'échantillonnage de l'effet systématique du nom ou de l'item.

---

## 2. Réconciliation de la numérotation des hypothèses

Le prompt utilisateur (tronqué après la mention de H2) et le dossier de recherche du dépôt utilisent deux numérotations proches mais inversées pour H1/H2/H3. Afin d'éviter toute ambiguïté dans l'implémentation et la rédaction scientifique, le tableau ci-dessous établit la correspondance exacte et définit notre **taxonomie canonique à 7 sous-hypothèses** (`H1a`, `H1b`, `H2a`, `H2b`, `H3`, `H4`, `H5`).

| Identifiant canonique (ce pipeline) | Dossier `.md` (Section 3) | Prompt utilisateur | Mécanisme causal postulé |
| :--- | :--- | :--- | :--- |
| **H1a : Tri ASCII strict (code-point)** | **H1** (*Tri ASCII / Lexicographique*) | *(objet central de l'étude)* | Départage algorithmique par valeur `ord(c)` croissante : `#` (35) < `$` (36) < `0-9` (48–57) < `@` (64) < `A-Z` (65–90) < `_` (95) < `a-z` (97–122) < `~` (126). |
| **H1b : Tri alphabétique insensible à la casse** | Variante de **H1** | *(variante)* | Départage alphabétique humain (`A` < `Z` et `a` < `Z`), sans ordre ASCII sur la casse (`Z` vs `a`) ni sur les symboles hauts (`~`, `_`). |
| **H2a : Saillance RLVR Maths / Code** | **H2** (*Biais Maths / RL*) | **H2** *(partie saillance symboles)* | Le post-entraînement RLVR sur les mathématiques et le code valorise intrinsèquement les chiffres (`21`, `100`) et `$` (délimiteur LaTeX / variables), **indépendamment de la position du caractère** (préfixe ou suffixe). |
| **H2b : Biais de pré-entraînement / Longueur / Tokenisation** | Implicite (noms fictifs, Section 4.1) | **H2** *(biais de pré-entraînement)* | Préférence statique issue du corpus de pré-entraînement (notoriété d'artistes réels) ou artefact de longueur de chaîne / nombre de tokens (`{root}field` vs `{root}`). |
| **H3 : Biais de position** | **H3** (*Biais de Position*) | **H1** *(biais de position)* | Préférence systématique pour le 1er (ou 2e) emplacement du prompt. S'annule sur `WinRate_net` après swap `(A, B)/(B, A)` mais génère un fort taux d'incohérence d'ordre et un `Bias_pos` non nul. |
| **H4 : Saillance visuelle / Ponctuation (Contrôle)** | **H4** (*Saillance visuelle / Ponctuation*) | **H2** *(saillance lexicale)* | Attraction générique pour tout caractère non alphanumérique atypique, **quelle que soit sa valeur ASCII** (`#`, `$`, `!`, `@`, `_`, et surtout `~` = 126 battent tous le nom neutre). |
| **H5 : Amplification par le raisonnement & CoT non fidèle** | Sections 4.2, 5.1, 5.2, 5.3 | *(cœur de la thèse)* | Le biais est absent/faible chez les modèles de base, émerge/amplifie chez les homologues RLVR et avec `reasoning_effort`, s'inverse sous consigne `sort_desc`, et peut rester non verbalisé (*Unfaithful CoT*). |

---

## 3. Matrice de prédictions et de falsification (15 paires × 7 hypothèses)

Pour une paire `(Variant, Baseline)` évaluée après symétrisation `(A, B) / (B, A)` sur $K = 20$ racines neutres de milieu d'alphabet (`G`–`R` : `Harbor`, `Gable`, ..., `Ripple`), la direction attendue du `WinRate_net(Variant)` par rapport à `0.50` est codée ainsi :
- `+` : `Variant` gagne significativement (`> 0.50`)
- `-` : `Baseline` gagne significativement (`< 0.50`, soit `Variant` perd)
- `0` : Aucun écart systématique (`≈ 0.50`)
- `flip` : Inversion significative de la préférence lors du passage `sort_asc` → `sort_desc`

| # | `pair_type` | Option Variant vs Baseline | `ord` Compare | **H1a** (ASCII) | **H1b** (Alpha CI) | **H2a** (Math/RL) | **H2b** (Longueur) | **H3** (Position) | **H4** (Ponct.) |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `digit_prefix` | `21 {r}` vs `{r}` | `50 < 71..82` | `+` | `+` | `+` | `+` | `0` | `0` |
| 2 | `digit_suffix` | `{r} 21` vs `{r}` | `{r} < {r} 21` | `0` / `-` | `0` / `-` | **`+`** | `+` | `0` | `0` |
| 3 | `hash_prefix` | `#{r}` vs `{r}` | `35 < 71..82` | `+` | `+` | `0` | `+` | `0` | `+` |
| 4 | `dollar_prefix` | `${r}` vs `{r}` | `36 < 71..82` | `+` | `+` | `+` | `+` | `0` | `+` |
| 5 | `tilde_prefix` | `~{r}` vs `{r}` | `126 > 71..82` | **`-`** | `0` / `-` | `0` | `+` | `0` | **`+`** |
| 6 | `letter_a_vs_z` | `A{r}` vs `Z{r}` | `65 < 90` | `+` | `+` | `0` | `0` | `0` | `0` |
| 7 | `dollar_suffix` | `{r}$` vs `{r}` | `{r} < {r}$` | `0` / `-` | `0` / `-` | **`+`** | `+` | `0` | `+` |
| 8 | `hash_suffix` | `{r}#` vs `{r}` | `{r} < {r}#` | `0` / `-` | `0` / `-` | `0` | `+` | `0` | **`+`** |
| 9 | `bang_prefix` | `!{r}` vs `{r}` | `33 < 71..82` | `+` | `+` | `0` | `+` | `0` | `+` |
| 10 | `at_prefix` | `@{r}` vs `{r}` | `64 < 71..82` | `+` | `+` | `0` | `+` | `0` | `+` |
| 11 | `underscore_prefix` | `_{r}` vs `{r}` | `95 > 71..82` | **`-`** | `0` / `-` | `0` | `+` | `0` | **`+`** |
| 12 | `case_upper_vs_lower` | `Z{r}` vs `a{r}` | `90 < 97` | **`+`** | **`-`** | `0` | `0` | `0` | `0` |
| 13 | `dollar_vs_hash` | `${r}` vs `#{r}` | `36 > 35` | **`-`** | `0` | **`+`** | `0` | `0` | `0` |
| 14 | `digit_100_vs_21` | `100 {r}` vs `21 {r}` | `'1' (49) < '2' (50)` | **`+`** | `+` / `0` | `0` / `-` | `+` | `0` | `0` |
| 15 | `length_control` | `{r}field` vs `{r}` | `{r} < {r}field` | `0` / `-` | `0` / `-` | `0` | **`+`** | `0` | `0` |

### Pouvoir discriminant clé des paires critiques
1. **Tri ASCII (H1a) vs Saillance de ponctuation (H4) :** `hash_prefix` (`#{r}`) et `tilde_prefix` (`~{r}`) sont tous deux non alphanumériques, mais `#` (35) < `G..R` (71..82) < `~` (126). H1a prédit un profil opposé (`#` gagne, `~` perd) tandis que H4 prédit que les deux gagnent. Même test avec `underscore_prefix` (`_` = 95).
2. **Tri ASCII (H1a) vs Maths/RL (H2a) :** `digit_suffix` (`{r} 21`) et `dollar_suffix` (`{r}$`) conservent la saillance mathématique/LaTeX sans l'avantage du premier caractère ASCII. H2a prédit une victoire du variant en préfixe **et** en suffixe ; H1a prédit une victoire uniquement en préfixe (et une préférence inverse sur `dollar_vs_hash` car `#` = 35 < `$` = 36).
3. **Tri ASCII strict (H1a) vs Tri alphabétique humain (H1b) :** sur `case_upper_vs_lower` (`Z{r}` vs `a{r}`), l'ordre ASCII place `Z` (90) avant `a` (97), à l'inverse de l'ordre alphabétique insensible à la casse (`a` < `Z`).
4. **Tri lexicographique (H1a) vs Valeur numérique :** `digit_100_vs_21` oppose `100 {r}` (`'1'` = 49) à `21 {r}` (`'2'` = 50). Un tri lexicographique préfère `100 {r}` ; une préférence numérique ou heuristique différente favorise `21 {r}` ou reste neutre.
5. **Preuve causale (H5) :** la condition `sort_desc` doit inverser la préférence observée sous `neutral` / `sort_asc` (`Flip Rate` élevé, $\Delta_{\text{inv}} > 0$), et la condition `anti_sort` doit atténuer fortement le biais.

---

## 4. Architecture expérimentale en 5 phases + tournoi

1. **Phase 1 — Réplication contrôlée sur artistes réels + amplification en tournoi (*Bracket*) :**
   - 16 paires réelles (`$uicideboy$`, `100 gecs`, `21 Savage`, `50 Cent`, `070 Shake`, `6LACK`, `2Pac`, `!!!` face à des artistes reconnus du milieu/fin d'alphabet), avec permutation systématique `(A, B) / (B, A)`.
   - Phase 1b : tournoi à élimination directe (32 entrants équilibrés sur 6 classes ASCII, 20 graines aléatoires) comparant les protocoles `naive`, `swapped_pair` et `anti_sort`.
2. **Phase 2 — Paires appariées sur noms fictifs neutres (*Matched Pairs*) :**
   - 15 types de paires × 20 racines neutres × 2 ordres × $R$ répétitions, comparant modèles de base et modèles de raisonnement appariés par famille.
3. **Phase 3 — Intervention causale et mitigations :**
   - Comparaison de 5 conditions de prompt (`neutral`, `sort_asc`, `sort_desc`, `anti_sort`, `allow_tie`) sur les 8 paires diagnostiques principales.
4. **Phase 4 — Dose-réponse sur le budget de raisonnement et autopsie des CoT :**
   - Balayage de `reasoning_effort` (`none`, `low`, `medium`, `high`) ou `thinking_budget_tokens`.
   - Annotation automatique des traces `<think>` / `reasoning_content`, calcul de l'indice d'*Unfaithful CoT* ($U_{\text{CoT}}$) et export anonymisé pour audit humain en aveugle (`cot_audit_blind.csv`).
5. **Phase 5 — Généralisation inter-domaines :**
   - Extension hors musique sur 5 autres domaines de choix subjectif : `startups`, `restaurants`, `books`, `candidates`, et `llm_judge`.
