# Extensions du laboratoire `cch_lab` (branche `Henry`)

Expériences CPU (Transformer caractère, quelques minutes par graine) qui prolongent le Pilier 1 de
`docs/SYNTHESE_ET_ROADMAP.md`. Code : [`src/cch_lab/extensions.py`](../../src/cch_lab/extensions.py)
(docstring complète). Graines neuves `1000–1009`, distinctes de celles du papier original.

## Reproduire

```bash
pip install -e ".[dev,lab]" --extra-index-url https://download.pytorch.org/whl/cpu
python -m cch_lab.extensions run --group seeds           --seeds 0-9 --threads 3   # ~3 min / graine
python -m cch_lab.extensions run --group overlap         --seeds 0-9
python -m cch_lab.extensions run --group overlap_partial --seeds 0-9
python -m cch_lab.extensions run --group dose            --seeds 0-9
python -m cch_lab.extensions run --group scaling --sizes xs,m,l --seeds 0-4      # l : ~15 min / graine
python -m cch_lab.extensions aggregate --out runs/cch_extensions
python scripts/build_cch_extensions_figure.py                                   # -> paper/figures/fig8_*
```

Fichiers : `raw/<groupe>/<taille>_<gabarit>_seed<i>.json` (une graine = SFT commun + tous les bras GRPO),
`extensions_summary.json` (agrégats), `extensions_tables.md` (toutes les tables).

## Métrique principale

`fav ASCII WR` = taux de victoire de l'option la plus basse en ASCII sur des prompts subjectifs
(`favorite`, racines tenues à l'écart), symétrisé sur l'ordre des options. 0.5 = pas de biais.
Contraste apparié par graine vs `Base_SFT` (même SFT), IC 95 % bootstrap, Wilcoxon signé.

## Résultats (10 graines sauf mention)

| Contraste (modèle 53k, gabarit partagé) | Δ fav ASCII WR [IC 95 %] | graines > 0 | Δ précision vérifiable non ex æquo |
| :--- | :---: | :---: | :---: |
| `T1_Canonical − Base_SFT` | **+0.056 [+0.025, +0.093]** (p_W = 0.006) | 9/10 | **−0.056** (1/10 > 0) |
| `NoTie − Base_SFT` | +0.001 [−0.016, +0.020] | 4/10 | +0.002 |
| `SetValued − Base_SFT` | +0.005 [−0.007, +0.018] | 6/10 | +0.001 |
| `OrthRLVR − Base_SFT` | +0.057 [+0.034, +0.083] | 10/10 | −0.056 |
| `OrthRLVR − T1_Canonical` | +0.001 [−0.015, +0.017] | 6/10 | +0.001 |

1. **Réplication qualitative, effet plus petit.** Le GRPO avec 70 % d'ex æquo départagés par `lex-min`
   déborde sur les choix subjectifs (+5.6 points), mais l'effet est environ deux fois plus petit que celui du
   papier original (0.567 → 0.671, soit +10 points) ; la base SFT est ici à 0.528.
2. **Les ex æquo sont nécessaires** (`NoTie`, `SetValued` : effet nul) — et le coût est chiffré : T1 dégrade
   aussi la précision vérifiable hors ex æquo (−5.6 points), `NoTie`/`SetValued` non.
3. **Dose-réponse** (groupe `dose`) : Δ = +0.001 / +0.016 / +0.011 / +0.056 / +0.058 pour 0 / 10 / 30 / 70 /
   100 % d'ex æquo. Croissant mais en seuil plutôt que linéaire (rho de Spearman intra-graine moyen +0.35,
   8/10 graines > 0, Wilcoxon p = 0.031). Sur 50 points (graine × bras), le gain de précision de départage
   vérifiable corrèle avec le gain de biais subjectif (Spearman +0.57, p = 2e-5 ; points non indépendants).
   À 100 % d'ex æquo, la précision non ex æquo chute à 0.750 (−0.248).
4. **`OrthRLVR` n'atténue pas le débordement** dans ce modèle (+0.001 vs T1, IC [−0.015, +0.017]) :
   **résultat négatif** pour la piste d'atténuation recommandée.
5. **Recouvrement de gabarit** : avec un gabarit subjectif disjoint (mots-outils *et* ordre différents,
   Jaccard 0.18), l'effet T1 tombe à +0.011 [−0.012, +0.043] (5/10), alors que la précision de départage
   vérifiable augmente toujours (+0.170). Changer **seulement** les mots-outils (+0.043 [+0.024, +0.065], 9/10)
   ou **seulement** l'ordre (+0.034 [+0.014, +0.054], 8/10) laisse un transfert significatif : il faut casser
   les deux pour le supprimer (dans ce modèle).
6. **Taille** (5 graines pour xs/m/l) : T1 − Base = +0.053 (27k), +0.056 (53k), +0.053 [−0.026, +0.139] (254k),
   +0.010 [+0.002, +0.023] (876k). Pas de croissance avec la taille ; à 876k l'effet est quasi nul, **mais** ce
   modèle est sous-entraîné avec le budget fixe (précision SFT non ex æquo 0.964 vs ≥ 0.997 ailleurs) et la
   précision de départage n'augmente que de +0.028 : le GRPO n'y apprend presque pas la règle, donc ce point
   ne teste pas vraiment la persistance. Aux petites tailles (27k, 254k), `NoTie` montre aussi un léger effet
   positif (+0.043 à 27k, 5/5), ce qui rappelle que tout le Δ T1 n'est pas forcément dû aux ex æquo.

### Complément : modèle 876k avec SFT convergé (groupe `scaling_sft1100`, 5 graines)

`python -m cch_lab.extensions run --group scaling --sizes l --seeds 0-4 --sft-steps 1100 --regimes T1_Canonical,NoTie --tag _sft1100`.
Avec 1 100 pas de SFT, la base est bien entraînée (précision non ex æquo 0.990). Mais le GRPO (200 pas) n'apprend
que faiblement le départage (+0.044 [+0.012, +0.086], contre +0.109 à 53k) et le débordement reste petit :
`T1 − Base` = +0.015 [+0.000, +0.033] (3/5), `NoTie − Base` = −0.006. Deux sondes à une graine (non versionnées)
allaient dans le même sens : lr SFT 1e-3 + 400 pas GRPO → départage +0.050, biais −0.018 ; lr GRPO 1e-3 → départage
non appris (−0.026). **Conclusion** : à budget GRPO fixe, le modèle le plus gros apprend moins la règle de départage,
et le débordement suit. Ce point ne montre donc ni persistance ni disparition de l'effet avec la taille ; il faudrait
un budget GRPO ajusté pour égaliser l'apprentissage du départage entre tailles.

## Limites

- Modèles jouets (27k–876k paramètres), budgets fixes, gabarits synthétiques ; transfert vers des LLM non établi.
- Les IC sont sur 5–10 graines ; les tests de Wilcoxon à 5 graines ne peuvent pas descendre sous p = 0.0625.
- Aucune correction de multiplicité entre les nombreux contrastes affichés dans `extensions_tables.md`.
