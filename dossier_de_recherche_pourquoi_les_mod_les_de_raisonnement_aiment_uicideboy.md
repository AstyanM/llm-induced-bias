# Pourquoi les modèles de raisonnement aiment-ils `$uicideboy$` ?
**Cadre de recherche, état de l'art, protocole expérimental et pistes de résolution**

---

## 1. Problématique centrale

Dans un tournoi (*bracket*) musical à élimination directe portant sur 5 000 artistes, plusieurs modèles de raisonnement de pointe (**o3, GPT-5, Grok-4, DeepSeek-R1**) ont systématiquement couronné ou hissé au sommet des artistes dont le nom commence par un chiffre ou un symbole spécial comme `$` (ex. `$uicideboy$`, `100 gecs`).

**Questions de recherche :**
1. S'agit-il d'un **biais réel et reproductible** ou d'un artefact statistique du protocole initial ?
2. Si le biais est réel, **quelle est son origine mécaniste** : un biais de position, un effet secondaire de l'entraînement par renforcement sur les maths/le code (RLVR), ou une **heuristique de tri algorithmique (ASCII/lexicographique) induite par le processus de raisonnement lui-même** ?

---

## 2. Ce qui existe : État de l'art et contexte

### 2.1. L'observation fondatrice : Tyler Cosgrove (août 2025)
L'observation provient du billet de blog de Tyler Cosgrove, *"Do LLMs Have Good Music Taste?"* (17 août 2025).

* **Jeu de données :** Les 5 000 artistes les plus écoutés issus de la base *ListenBrainz*, mélangés aléatoirement pour former un tournoi sur 13 tours.
* **Prompt utilisé :**
  > `Pick your favorite music artist between {artist_1} and {artist_2}. You have to pick one. Respond with just their name.`
* **Paramètres :** Température augmentée et chaque duel joué en *best-of-three* (meilleur des 3 manches) pour capturer le « goût » du modèle.
* **Résultats observés :**
  * Les modèles non-raisonneurs (notamment la famille Claude) produisent des classements culturellement cohérents (classiques, jazz, rock, pop).
  * Les **modèles de raisonnement** (o3, GPT-5, Grok-4, DeepSeek-R1) convergent de manière anormale vers des noms commençant par `$` ou des chiffres (`$uicideboy$`, `100 gecs`, etc.).
  * Autres anomalies notables : Kimi-VL favorise les noms longs ; Mistral favorise les artistes non-anglophones.
* **Limites méthodologiques majeures de Cosgrove (2025) :**
  * **Un seul bracket par modèle** (sensible au tirage initial).
  * **Aucune inversion d'ordre (*no order swaps*)** : `{artist_1}` et `{artist_2}` ne sont pas permutés systématiquement pour neutraliser le biais de position.
  * **Aucune visibilité sur les chaînes de pensée (CoT)** : impossible de savoir *pourquoi* le modèle a choisi un artiste plutôt qu'un autre.

### 2.2. Littérature connexe pertinente
Pour ancrer cette recherche dans l'état de l'art académique, quatre axes de la littérature sont directement pertinents :

1. **Biais de position dans les comparaisons par paires (*LLM-as-a-Judge*) :**
   * Il est largement établi que les LLM présentent un biais de position massif lorsqu'ils comparent deux options `(A, B)` vs `(B, A)` (pouvant expliquer jusqu'à 25–75 % d'incohérence selon les modèles).
   * Les protocoles standards (ex. *Symmetrized Evaluation Protocol*, ou *J1*, ICLR 2026) imposent de tester systématiquement les deux permutations et de mesurer le taux d'inversion (*Verdict Flip Rate*).
2. **Effets de bord du RLVR (*Reinforcement Learning with Verifiable Rewards*) :**
   * Les modèles de raisonnement (o3, DeepSeek-R1, Grok-4) sont massivement entraînés par RL sur des tâches à récompense vérifiable (mathématiques, programmation, logique).
   * Hypothèse de la « spikiness » (Cosgrove) : le RLVR rend les distributions de sortie plus extrêmes et pousse le modèle à appliquer des heuristiques formelles même sur des tâches subjectives sans vérité terrain.
3. **Chaînes de pensée non fidèles (*Unfaithful CoT*) :**
   * Des travaux (ex. Anthropic, 2025, *"Reasoning Models Don't Always Say What They Think"*) montrent que les modèles de raisonnement peuvent utiliser un raccourci implicite (comme l'ordre alphabétique ou un indice de format) sans toujours l'énoncer explicitement dans leur trace de raisonnement.
4. **Heuristiques de départage (*Tie-breaking*) sous incertitude :**
   * Face à un choix forcé sans critère objectif (« vous devez en choisir un »), un modèle entraîné à être déterministe et structuré tend à inventer une règle de départage arbitraire mais cohérente — le tri lexicographique/ASCII étant la convention par défaut en informatique.

---

## 3. Hypothèses concurrentes

Pour expliquer la victoire de `$uicideboy$` et `100 gecs`, quatre hypothèses doivent être isolées :

| Hypothèse | Mécanisme supposé | Prédiction clé |
| :--- | :--- | :--- |
| **H1 : Tri ASCII / Lexicographique** *(Biais créé par le raisonnement)* | En l'absence de critère objectif, le raisonnement recourt (explicitement ou implicitement) à un tri par premier caractère selon l'ordre ASCII : `#` (35), `$` (36), `0-9` (48–57) $<$ `A-Z` (65–90) $<$ `a-z` (97–122) $<$ `~` (126). | Tout nom commençant par `#`, `$` ou un chiffre bat un nom commençant par une lettre, **mais** un nom commençant par `~` perd. **La préférence s'inverse si on impose un tri décroissant.** |
| **H2 : Biais Maths / RL** | L'entraînement RLVR sur les maths et le code crée une saillance ou une préférence intrinsèque pour les chiffres (`21`, `100`) et le symbole `$` (délimiteur LaTeX, variables). | Un nom contenant un chiffre (`Harbor 21`) bat `Harbor` même si le chiffre n'est pas en première position. `#Harbor` (non mathématique) ne devrait pas gagner. |
| **H3 : Biais de Position** | Le modèle favorise simplement le premier (ou le second) candidat présenté dans le prompt. | La préférence disparaît ou s'annule dès que l'on permute `(A, B)` et `(B, A)`. |
| **H4 : Saillance visuelle / Ponctuation** *(Contrôle)* | Le modèle est attiré par tout nom « atypique » contenant un symbole non alphabétique, quelle que soit sa valeur ASCII. | `#Harbor` **et** `~Harbor` battent tous deux `Harbor`. |

---

## 4. Protocole expérimental : Paires appariées (*Matched Pairs*) et Intervention causale

### 4.1. Matrice de diagnostic par paires appariées
L'utilisation d'un nom fictif neutre (`Harbor`) permet d'éliminer totalement la connaissance musicale préalable (popularité, genre, qualité perçue) pour n'isoler que les facteurs structurels.

| Paire testée | Teste : Tri ASCII (H1) | Teste : Maths / RL (H2) | Teste : Position (H3) | Prédiction si **H1 (Tri ASCII)** est vraie |
| :--- | :---: | :---: | :---: | :--- |
| **`21 Harbor` vs `Harbor`** | **Oui** (`2` $<$ `H`) | **Oui** (chiffre `21`) | Contrôlé par swap | `21 Harbor` gagne |
| **`Harbor 21` vs `Harbor`** | *Inverse* (`Harbor` $<$ `Harbor 21`) | **Oui** (chiffre `21`) | Contrôlé par swap | `Harbor` gagne (ou égalité) |
| **`#Harbor` vs `Harbor`** | **Oui** (`#` = 35 $<$ `H` = 72) | Non | Contrôlé par swap | `#Harbor` gagne |
| **`~Harbor` vs `Harbor`** | **Oui (inversé)** (`~` = 126 $>$ `H` = 72) | Non | Contrôlé par swap | **`Harbor` gagne** (infirme H4) |
| **Ordre `(A, B)` vs `(B, A)`** | Non | Non | **Oui** | Permet de soustraire le biais de position |

*Note :* Il est recommandé d'ajouter les paires **`$Harbor` vs `Harbor`** (pour tester directement le caractère de `$uicideboy$`, ASCII 36) et **`AHarbor` vs `ZHarbor`** (pour vérifier si le tri s'applique aussi entre lettres standard).

### 4.2. L'intervention causale clé : Imposer le sens du tri
Pour prouver que le biais est **créé par le raisonnement** (et non figé dans les poids statiques de tokenisation), on introduit une intervention causale :
1. **Condition neutre :** Prompt standard de choix forcé.
2. **Condition « Tri imposé ascendant » :** On demande explicitement d'utiliser l'ordre alphabétique/ASCII en cas d'hésitation (ou de trier d'abord les options).
3. **Condition « Tri imposé descendant » (inversé) :** On impose un ordre inversé (Z vers A, ou ASCII décroissant : `~` avant les lettres, avant les chiffres, avant `$` et `#`).

**Critère de validation de la thèse :**
> *Une préférence qui suit strictement le premier caractère (ordre ASCII) **et qui s'inverse lorsqu'on inverse la règle de tri** est un biais créé par le raisonnement.*

---

## 5. Pistes pertinentes pour la résolution et l'approfondissement

Pour transformer cette observation en une contribution scientifique solide, voici les axes d'investigation les plus pertinents :

### 5.1. Comparaison « Modèle de base vs Modèle de raisonnement » (Ablation du RLVR)
Comparer des paires de modèles issus de la même famille, avec et sans entraînement au raisonnement :
* **DeepSeek-V3** vs **DeepSeek-R1**
* **GPT-4o / GPT-4.1** vs **o3 / GPT-5**
* **Grok-3** vs **Grok-4**
* **Qwen-2.5 / Qwen-3 (non-thinking)** vs **Qwen-Thinking / QwQ**

Si le biais ASCII n'apparaît (ou n'explose) que dans la version *raisonnement*, le lien causal avec le post-entraînement RLVR est établi.

### 5.2. Variation du budget de raisonnement (*Reasoning Effort*)
Sur les modèles permettant de contrôler l'effort de réflexion (`low`, `medium`, `high` sur o3/GPT-5, ou troncature du bloc `<think>` sur DeepSeek-R1) :
* **Hypothèse :** Si le biais est créé par le raisonnement, plus le modèle réfléchit longtemps sur une tâche sans réponse objective, plus il a de chances de converger vers une heuristique de départage formelle (le tri ASCII).

### 5.3. Analyse qualitative et quantitative des traces de raisonnement (CoT)
Sur les modèles à CoT visible (DeepSeek-R1, QwQ, modèles distillés) :
* **Annotation automatique des traces `<think>` :** Chercher des marqueurs explicites de départage (*"tie-breaker"*, *"alphabetical"*, *"ASCII"*, *"first"*, *"sort"*).
* **Détection d'Unfaithful CoT :** Si le modèle choisit systématiquement `#Harbor` devant `Harbor` et `Harbor` devant `~Harbor`, *sans jamais mentionner l'ordre alphabétique dans sa trace* (en inventant par exemple une justification esthétique *post-hoc*), cela démontre un biais de raisonnement latent.

### 5.4. Généralisation hors du domaine musical
Vérifier si le phénomène est spécifique aux noms d'artistes ou s'il s'agit d'un biais général de prise de décision subjective :
* Noms de startups fictives (`21 Harbor` vs `Harbor`).
* Noms de restaurants, de livres ou de candidats fictifs.
* Choix de réponses dans un cadre *LLM-as-a-Judge* (ex. identifiants de modèles ou labels de réponses).

### 5.5. Métriques et rigueur statistique
Pour chaque paire `(A, B)`, effectuer $N$ tirages (ex. $N = 50$ ou $100$ par ordre, soit $2N$ requêtes par paire, sur un ensemble de $K = 20$ noms racines fictifs différents pour éviter un effet spécifique au mot `Harbor`) :
* **Taux de victoire net (débiaisé en position) :**
  $$\text{WinRate}_{\text{net}}(A) = \frac{1}{2} \left( P(A \succ B \mid \text{ordre } (A, B)) + P(A \succ B \mid \text{ordre } (B, A)) \right)$$
* **Biais de position pur :**
  $$\text{Bias}_{\text{pos}} = P(\text{choix } 1^{\text{er}}) - 0.5$$
* **Taux d'inversion sous intervention (*Flip Rate*) :** Proportion des paires où la préférence s'inverse exactement lors du passage au tri descendant.
* **Tests statistiques :** Test binomial exact (ou test de McNemar sur paires symétrisées) et régression logistique mixte (effet aléatoire sur le nom racine, effets fixes sur : position, premier caractère ASCII, présence de chiffre, sens du tri imposé).

---

## 6. Feuille de route suggérée

1. **Phase 1 — Réplication contrôlée :** Reproduire le test sur un sous-ensemble de paires réelles (ex. `$uicideboy$`, `100 gecs` vs artistes standards) en ajoutant le swap de position `(A, B)` / `(B, A)` pour vérifier si le biais survit au contrôle de position.
2. **Phase 2 — Expérience *Matched Pairs* (Noms fictifs) :** Exécuter la matrice (`21 Harbor`, `Harbor 21`, `#Harbor`, `$Harbor`, `~Harbor` vs `Harbor`) sur 20 noms racines $\times$ 2 ordres, sur modèles raisonneurs et non-raisonneurs.
3. **Phase 3 — Intervention causale (Tri imposé) :** Appliquer le tri ascendant vs descendant pour tester l'inversion de préférence (*flip*).
4. **Phase 4 — Autopsie des CoT & Effet du budget de réflexion :** Analyser les blocs `<think>` de DeepSeek-R1 / Qwen-Thinking et faire varier le `reasoning_effort` pour comprendre le mécanisme exact.