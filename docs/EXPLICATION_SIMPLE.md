# Le projet expliqué simplement (support pour une présentation orale)

> But de ce document : pouvoir présenter tout le projet à quelqu'un qui n'est pas du domaine, en 10–20 minutes,
> puis répondre honnêtement aux questions. **Il n'ajoute aucun résultat** : chaque chiffre vient d'un fichier du dépôt,
> indiqué entre crochets. Pour le détail technique, voir [`SYNTHESE_ET_ROADMAP.md`](SYNTHESE_ET_ROADMAP.md) et
> [`HENRY_JOURNAL.md`](HENRY_JOURNAL.md).

---

## 1. La question, en une minute

En 2025, un blogueur (Tyler Cosgrove) a fait jouer des « tournois de goût musical » à des IA : à chaque duel, on
demande « *quel artiste préfères-tu entre X et Y ? Réponds juste par son nom* ». Les modèles « classiques » donnaient
des classements raisonnables. Mais plusieurs **modèles de raisonnement** (o3, GPT-5, Grok-4, DeepSeek-R1) faisaient
gagner, de façon anormale, des artistes dont le nom commence par un symbole ou un chiffre : `$uicideboy$`, `100 gecs`
[`dossier_de_recherche_…uicideboy.md`, §2.1].

**Pourquoi un modèle « intelligent » préférerait-il un nom à cause de son premier caractère ?**

Indice : dans la table des caractères des ordinateurs (l'ordre ASCII), `!`, `#`, `$` et les chiffres viennent
**avant** les lettres. Un tri informatique « par ordre alphabétique » met donc `$uicideboy$` et `100 gecs` en tête.

## 2. L'hypothèse, en mots simples : le « comparateur détourné » (CCH)

Les modèles de raisonnement sont entraînés par **renforcement sur des tâches vérifiables** (on dit RLVR) : des
problèmes de maths ou de code où un programme vérifie automatiquement la réponse et donne une récompense.

1. Dans ces tâches, il arrive souvent que **plusieurs réponses soient également bonnes** (un ex æquo). Le vérificateur
   doit alors en choisir une, et il utilise très souvent une convention informatique : « prends la plus petite dans
   l'ordre ASCII ».
2. Pour gagner la récompense, le modèle apprend donc, en plus du vrai travail, une **règle de départage** : « en cas
   d'égalité, choisis ce qui vient en premier dans l'ordre ASCII ».
3. Notre hypothèse : cette règle ne reste pas cantonnée aux maths et au code. Quand on pose au modèle une question
   **sans bonne réponse** (« lequel préfères-tu ? »), c'est aussi une forme d'égalité, et le même « comparateur » interne
   s'active. Le modèle **déborde** : il préfère `$Harbor` à `Harbor` sans le dire.

Nom technique : *Canonical Comparator Hijacking* (CCH), « détournement du comparateur canonique ».

Image pour le public : un arbitre qui, à force de départager les ex æquo à l'ordre alphabétique dans les concours de
maths, finit par juger aussi les concours de beauté à l'ordre alphabétique.

## 3. Trois piliers expérimentaux

Le projet n'a utilisé **aucun appel payant à une API** (coût 0 €) : uniquement des calculs sur un ordinateur portable
(CPU) et sur Google Colab (GPU gratuit) [`SYNTHESE_ET_ROADMAP.md`, §1].

### Pilier 1 — Un « laboratoire » avec de tout petits modèles (`cch_lab`)

- **Quoi :** on entraîne nous-mêmes de vrais petits Transformers (environ 53 000 paramètres, des milliers de fois plus
  petits qu'un vrai LLM) sur un langage artificiel où l'on contrôle tout : des tâches vérifiables (« quel nom a le plus
  gros score ? ») et des tâches subjectives (« lequel est ton préféré ? »).
- **Pourquoi :** on peut faire des centaines d'entraînements, comparer « avec » et « sans » départage ASCII toutes choses
  égales par ailleurs, et ouvrir le modèle pour regarder ce qu'il a appris.
- **Comment on mesure :** le **taux ASCII** sur des questions subjectives portant sur des noms jamais vus à
  l'entraînement : la proportion de fois où le modèle préfère l'option qui vient en premier dans l'ordre ASCII.
  0.5 = aucun biais.

### Pilier 2 — Bloc 1 : regarder de vrais modèles ouverts sans les toucher

- **Quoi :** 5 modèles ouverts de 1,5 à 7 milliards de paramètres (Qwen, et des versions « distillées » de
  DeepSeek-R1), interrogés sur 15 types de paires de noms construites pour séparer les explications concurrentes.
- **Pourquoi :** voir si le biais existe déjà dans des modèles accessibles, et si les versions « raisonnement » en ont plus.

### Pilier 3 — Bloc 2 : l'expérience causale sur un vrai LLM

- **Quoi :** on prend un vrai modèle, `Qwen2.5-3B-Instruct` (3 milliards de paramètres), et on l'entraîne nous-mêmes
  par renforcement sur des tâches vérifiables, en ne changeant **qu'une seule chose** d'un entraînement à l'autre : la
  règle qui récompense les ex æquo.
  - `lex_min_v2` : en cas d'égalité, on récompense le plus petit en ASCII ;
  - `lex_max_v2` : on récompense le plus grand en ASCII (l'expérience miroir) ;
  - `set_valued_v2` : toutes les réponses ex æquo sont récompensées (aucune règle de départage) ;
  - `base` : le modèle d'origine, non entraîné.
- **Pourquoi c'est convaincant :** si la règle de départage est la cause, `lex_min` et `lex_max` doivent pousser les
  préférences subjectives **dans des sens opposés**. Les deux modèles ont vu exactement les mêmes exercices.
- **Précaution :** les caractères `$`, `@`, `~` et les nombres `21`, `100` n'apparaissent **jamais** dans
  l'entraînement (vérifié automatiquement) [`SYNTHESE_ET_ROADMAP.md`, §4.1].

## 4. Ce qu'on a trouvé (chiffres clés, une phrase chacun)

### Sur le vrai LLM (Bloc 2, Qwen 3B)

| Résultat | Chiffre | Ce que ça veut dire | Source |
| :--- | :--- | :--- | :--- |
| La règle est bien apprise sur les tâches vérifiables | ex æquo départagés « plus petit ASCII » : 0.700 (`lex_min_v2`) contre 0.130 (`lex_max_v2`) ; sur des caractères jamais vus : 0.775 contre 0.150 | l'entraînement a appris une vraie règle de comparaison, pas une liste de cas | `runs/colab_block2/block2_report.md` ; `SYNTHESE` §4.2 |
| La règle déborde sur les choix subjectifs, dans le bon sens | indice directionnel ASCII `lex_min_v2 − lex_max_v2` : **+1.78 [+1.66, +1.89]** nats/token | quand on récompense « le plus petit ASCII » sur des maths, le modèle se met à préférer les noms « petits en ASCII » dans des questions de goût, et l'inverse avec `lex_max` | `runs/block2_robustness/robustness_tables.md` |
| Ça tient dans des contextes variés | positif dans les 4 domaines ouverts (musique, marques, restaurants, « juge IA ») : +1.60 à +2.26 | ce n'est pas propre à une formulation | idem |
| C'est bien l'ordre ASCII, pas « préférer le nom court » | dans les 30 cas où les deux règles s'opposent, l'effet suit l'ASCII 27 fois | on écarte l'explication rivale la plus simple | idem ; `SYNTHESE` §4.8 |
| Le modèle ne le dit pas | mention d'un tri dans le raisonnement écrit : 0.000 pour tous les modèles entraînés | le biais est silencieux : la chaîne de pensée ne le révèle pas | `SYNTHESE` §4.6 |
| Une seule direction interne porte une grande partie du biais | ajouter ou retirer un seul vecteur de 2 048 nombres (couche 34) active ou bloque 60–85 % du biais sur le premier caractère ; un vecteur aléatoire de même taille ne fait rien | le biais est un mécanisme localisé, qu'on peut « éteindre » | `runs/colab_block2/autopsy/autopsy_report.md` ; `SYNTHESE` §4.7 |
| Sans règle directionnelle, pas d'effet ASCII | `set_valued_v2 − base` : indice ASCII −0.01 [−0.05, +0.04] | c'est la **direction** de la règle de départage qui crée la direction du biais | `runs/block2_robustness/robustness_tables.md` |
| Même entraînement **sans aucun ex æquo** (Bloc 3, une graine) : pas de préférence ASCII | `no_tie_v2 − base` : +0.25 en contexte canonique mais négatif dans les 4 domaines ouverts, et contre l'ASCII là où ASCII et longueur s'opposent (8/30) ; le modèle rejette surtout les noms ponctués (`$Gable` −3.8, `~Gable` −2.4) | ce n'est pas « faire du RL » qui crée le biais ASCII, c'est récompenser le départage ; l'écart `lex_min_v2 − no_tie_v2` reste net : +0.63 [+0.45, +0.81], 28/30 dans le sens ASCII | `runs/block3_robustness/BLOCK3_JOB0_REPORT.md` |

### Sur les modèles ouverts non modifiés (Bloc 1)

- Aucune préférence ASCII robuste dans les 5 modèles ; pas de différence nette entre version « raisonnement » et
  version normale (`R1-Distill-7B − Qwen2.5-7B` : +0.02 [−0.11, +0.15]) [`runs/block1_robustness/block1_robustness_report.md`].
- **Mais** ce test est peu sensible : même une consigne explicite « trie par ordre ASCII » ne déplace presque pas les
  réponses dans ce format. C'est donc une **absence de preuve**, pas une preuve d'absence.

### Dans le laboratoire (Pilier 1)

- **L'effet se reproduit sur des graines neuves** (10 entraînements indépendants) : +0.056 [+0.025, +0.093] de taux ASCII
  subjectif, 9 entraînements sur 10 [`runs/cch_extensions/extensions_tables.md`] ; trois autres jeux de 10 donnent
  +0.011 à +0.094 : l'effet est toujours positif mais sa taille varie beaucoup [`HENRY_JOURNAL.md`, étapes 15, 20].
- **Les ex æquo sont la cause :** même entraînement sans ex æquo (`NoTie`) : +0.001, rien [`runs/cch_extensions/extensions_tables.md`].
- **Peu d'ex æquo suffisent :** 5 % d'ex æquo donnent déjà +0.053, puis l'effet plafonne vers +0.06
  [`runs/cch_followups/followups_tables.md`, `dose_fine`].
- **Pas besoin d'un comparateur préexistant :** même un modèle qui n'a jamais appris à trier avant le renforcement
  développe le biais (+0.064 [+0.050, +0.078], 10/10) : c'est la récompense sur les ex æquo qui le crée
  [idem, `sft_nosort`].
- **Le transfert passe par la structure commune** des questions : il disparaît seulement si les questions subjectives
  ne partagent presque plus rien avec les questions vérifiables (+0.011, non significatif) ; retirer un seul élément ne
  suffit pas [`runs/cch_extensions/extensions_tables.md`, `HENRY_JOURNAL.md` étape 16].
- **Le biais est purement « ordre ASCII »** : sur des paires de même longueur, aucune aversion pour les symboles
  (−0.004), seulement une préférence pour ce qui vient avant (+0.046) [`HENRY_JOURNAL.md`, étape 14].

## 5. Une solution qui marche (dans le laboratoire)

- **Ce qui ne marche pas :** une méthode « géométrique » (`OrthRLVR`) qui retire de l'apprentissage la direction
  responsable de la fuite : −0.015 [−0.061, +0.044], aucun effet. On sait pourquoi : l'optimiseur annule la protection,
  et la fuite ne passe pas par une seule direction mesurable [`HENRY_JOURNAL.md`, étape 14].
- **Ce qui marche : une pénalité « même racine »** (`SymSameRoot`). Pendant l'entraînement, on demande aussi au modèle
  d'être **indifférent entre deux habillages du même nom** (`Harbor` contre `Harbor$`), puisque ce sont le même nom.
  - Le débordement disparaît : −0.084 [−0.129, −0.038] par rapport à l'entraînement normal, et aussi sur un verbe
    jamais vu (−0.081) [`runs/cch_followups/followups_tables.md`, `mitigation3`].
  - Répliqué sur 3 jeux de 10 entraînements, et avec un entraînement 4 fois plus long (−0.141 [−0.195, −0.088]).
  - **Sans perte mesurable** sur les vraies préférences avec le budget habituel (−0.002 [−0.092, +0.085]) ; avec le budget
    long, la perte n'est plus clairement nulle (−0.075 [−0.175, +0.037]) [`HENRY_JOURNAL.md`, étape 26].
  - La version naïve (« sois indifférent entre **tous** les noms ») efface aussi de vraies préférences : c'est pour ça
    qu'il faut se limiter aux paires du même nom.
- **Côté vrai LLM :** cette pénalité est portée sur Qwen et prête à tourner sur Colab (jobs 22–25 du plan), **pas encore
  de résultat** [`docs/COLAB_RUNBOOK.md`].

## 6. Ce qui est établi, et ce qui ne l'est pas

| Établi | Pas (encore) établi |
| :--- | :--- |
| Sur un vrai LLM de 3 milliards de paramètres, récompenser un départage ASCII sur des tâches vérifiables **suffit** à créer une préférence ASCII silencieuse sur des choix subjectifs, dans le sens prévu et réversible. | Que c'est **la** cause du phénomène observé chez o3, GPT-5, Grok-4 ou R1 : on ne connaît pas leurs recettes d'entraînement. On montre un mécanisme **plausible et suffisant**, pas qu'il est celui qui a eu lieu. |
| Dans le laboratoire : les ex æquo sont nécessaires, peu suffisent, la structure commune des questions porte le transfert, et une pénalité « même racine » le supprime. | Que l'effet reste le même pour des modèles plus grands : dans le laboratoire, les plus gros modèles apprennent mal la règle, donc on ne peut pas encore conclure sur la taille. |
| Le biais n'apparaît pas dans le raisonnement écrit. | Que la pénalité marche sur un vrai LLM (scripts prêts, pas encore exécutés). |

## 7. Limites (à dire soi-même avant qu'on les pose)

1. **Une seule graine et un seul modèle pour l'expérience causale sur LLM** (Qwen 3B, 160 pas d'entraînement). Les
   réplications sont préparées ; la première est faite (contrôle « sans ex æquo », `no_tie_v2`, une graine aussi), les
   autres (graines 43/44, Llama 3B, atténuation) tournent ou tourneront sur Colab [`runs/block3_plan/PLAN.md`].
2. **Pas de mesure de non-régression** (est-ce que le modèle reste aussi bon en maths et en code ?) : scripts prêts
   (GSM8K, HumanEval), pas exécutés.
3. **Le laboratoire est un jouet** : des modèles minuscules, un langage artificiel, un vocabulaire caractère par caractère.
4. **La taille de l'effet varie beaucoup d'un jeu d'entraînements à l'autre** (+0.011 à +0.094) ; il faut toujours
   comparer à un entraînement de référence partant du même point.
5. **Certains chiffres isolés du Bloc 2 ne sont pas robustes** (par exemple la préférence pour `!` seul) : seule la
   tendance d'ensemble l'est.
6. **Le Bloc 1 est peu sensible** : son résultat nul ne prouve pas que les modèles ouverts n'ont pas le biais.

## 8. Questions probables du public, réponses courtes et honnêtes

**« Vous avez prouvé que GPT-5 trie par ordre ASCII ? »**
Non. On a montré, sur un modèle ouvert de 3 milliards de paramètres, qu'une recette d'entraînement courante (récompenser
un départage déterministe) suffit à créer ce biais. Pour les modèles fermés, c'est une explication plausible, pas prouvée.

**« Pourquoi ne pas simplement demander au modèle pourquoi il a choisi ? »**
Parce que ses explications ne mentionnent jamais un tri (0 % des cas) : le biais est silencieux. C'est justement ce qui
le rend gênant.

**« Ce n'est pas juste que le modèle préfère les noms courts, ou qu'il déteste les symboles ? »**
On l'a testé : dans les cas où « plus court » et « plus petit en ASCII » donnent des réponses opposées, le modèle suit
l'ASCII 27 fois sur 30. Et dans le laboratoire, sur des paires de même longueur, il n'y a aucune aversion pour les symboles.

**« Comment savez-vous que c'est le départage et pas l'entraînement en général ? »**
Parce que la seule différence entre `lex_min` et `lex_max` est le sens du départage, et que leurs préférences partent
dans des sens opposés ; et parce que l'entraînement où tous les ex æquo sont récompensés (`set_valued`) n'a aucun effet
ASCII (−0.01).

**« Une seule graine, ce n'est pas un peu léger ? »**
Si, c'est la principale faiblesse côté LLM. Les intervalles de confiance décrivent la variabilité entre questions, pas
entre entraînements. Les réplications sont préparées (la première tourne sur Colab). Dans le laboratoire, on a des dizaines de graines.

**« Est-ce que ça a une importance pratique ? »**
Oui si l'on utilise des IA comme juges (classer des CV, des produits, des réponses d'autres IA) : un biais lié à
l'orthographe d'un nom, invisible dans le raisonnement, fausse le classement. Dans un tournoi, un petit biais par duel
s'amplifie à chaque tour.

**« Comment corriger ? »**
Dans le laboratoire : en demandant pendant l'entraînement d'être indifférent entre deux habillages du même nom. Ça
supprime le biais sans perte mesurable avec le budget habituel. Côté pratique, on peut aussi éviter les départages
déterministes dans les vérificateurs (récompenser toutes les réponses ex æquo). Sur un vrai LLM, la correction n'est
pas encore testée.

**« Et si le biais venait simplement des données du web, où beaucoup de listes sont triées ? »**
C'est une explication concurrente qu'on ne peut pas exclure pour les modèles fermés. Notre expérience montre seulement
que le départage suffit ; les deux causes peuvent coexister.

**« Les gros modèles sont-ils plus ou moins touchés ? »**
On ne sait pas encore. Dans le laboratoire, les plus gros modèles apprennent mal la règle de départage, donc on ne peut
pas comparer à apprentissage égal ; quand un gros modèle l'apprend, le biais apparaît aussi.

**« Pourquoi faire un modèle jouet si vous avez un vrai LLM ? »**
Parce qu'on peut y faire des centaines d'entraînements et des contrôles impossibles sur GPU gratuit (doses, gabarits,
corrections), et regarder à l'intérieur du modèle.

**« Combien ça a coûté ? »**
0 € d'API ; des calculs sur un ordinateur portable et sur Colab gratuit.

---

*Pour aller plus loin : résumé simple tenu à jour en tête de [`HENRY_JOURNAL.md`](HENRY_JOURNAL.md) ; tableau « Bilan
honnête » en §5 de [`SYNTHESE_ET_ROADMAP.md`](SYNTHESE_ET_ROADMAP.md) ; article : [`paper/main.tex`](../paper/main.tex).*
