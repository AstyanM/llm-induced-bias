# Suivis du laboratoire `cch_lab` — deuxième session (branche `Henry`)

Code : [`src/cch_lab/followups.py`](../../src/cch_lab/followups.py) (docstring complète). Tables auto-générées :
[`followups_tables.md`](followups_tables.md) ; agrégats : `followups_summary.json` ; données brutes par graine :
`raw/<groupe>/<taille>[_<gabarit>]_seed<i>.json`. Graines `1000 + i` (comme `runs/cch_extensions/`). Figure :
`python scripts/build_cch_followups_figure.py` → `paper/figures/fig9_cch_followups.{pdf,png}`.

Toutes les évaluations incluent les **paires appariées en longueur** (`symbol_pref`, `ascii_symbol`, `ascii_letter`,
voir `LENGTH_MATCHED_PAIR_DEFINITIONS` dans `src/sorting_is_not_choosing/stimuli.py`).

## Reproduire

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
python -m cch_lab.followups run --group mitigation       --seeds 0-9  --threads 2
python -m cch_lab.followups run --group mitigation_noise --seeds 0-9  --threads 2
python -m cch_lab.followups run --group mitigation2      --seeds 0-9  --threads 1
python -m cch_lab.followups run --group setvalued_lm     --seeds 0-9  --threads 2
python -m cch_lab.followups run --group template_ablation --seeds 0-9 --threads 2
python -m cch_lab.followups run --group dose_fine        --seeds 0-14 --threads 2
python -m cch_lab.followups run --group scaling_traj     --seeds 0-4  --threads 2   # taille l : ~1 h / graine
python -m cch_lab.followups run --group sft_confidence   --seeds 0-4  --threads 2   # signal GRPO après SFT, 4 tailles
python -m cch_lab.followups run --group mitigation3      --seeds 0-9  --threads 2   # SymSameRoot sur les SFT de `mitigation`
python -m cch_lab.followups run --group rep_seeds        --seeds 10-19 --threads 2  # graines neuves 1010-1019
python -m cch_lab.followups run --group sft_nosort       --seeds 0-9  --threads 2   # SFT sans tâches de tri
python -m cch_lab.followups run --group mitigation_ref   --seeds 0-9  --threads 2   # pénalité ancrée sur le SFT
python -m cch_lab.followups run --group scaling_lr --sizes l --seeds 0 --threads 2  # idem graines 2 et 4 (taux GRPO)
python -m cch_lab.followups aggregate
```

| Groupe | Question | Étape du journal |
|---|---|---|
| `mitigation`, `mitigation_noise` | Pourquoi `OrthRLVR` échoue ; plancher de bruit | 14 |
| `mitigation2`, `mitigation3`, `rep_seeds` | Pénalité de symétrie « même racine » (3 jeux de 10 SFT) | 15, 19, 20 |
| `template_ablation` | Quel élément du gabarit porte le transfert | 16 |
| `dose_fine` | Forme de la dose-réponse (11 doses × 15 graines) | 17 |
| `setvalued_lm` | `SetValued` et paires appariées en longueur | 19 |
| `scaling_traj`, `sft_confidence` | Taille avec budget GRPO ×4 ; signal GRPO après SFT | 21 |
| `sft_nosort` | Le comparateur appris au SFT est-il nécessaire ? | 22 |
| `mitigation_ref` | Pénalité ancrée sur la préférence du SFT (miroir du job LLM 25) | 24 |
| `scaling_lr` | Échec du 876k : taux d'apprentissage ? | 25 |

Analyses transversales dans `followups_tables.md` : comparaison des atténuations à la moyenne des 3 flux T1, ablations
et `sft_nosort` contre le gabarit/SFT standard (appariées par graine), lien entre le départage du SFT et le débordement.

**Reproductibilité bit à bit :** les résultats dépendent du nombre de fils `torch` (`--threads`) : l'ordre des
réductions flottantes change le SFT, et l'entraînement amplifie ces écarts. Avec le même `--threads`, deux exécutions
donnent exactement les mêmes nombres (vérifié : `Base_SFT` et `T1` identiques entre les groupes `mitigation` et
`mitigation_noise`, tous deux à `--threads 2`). Le groupe `mitigation2` a été lancé à `--threads 1` : il a donc son
propre SFT et ne se compare qu'à son propre `T1_Canonical`.
Les nombres dépendent **aussi de la version de `torch`** : avec `torch 2.16.0+cpu`, le `Base_SFT` de
`scaling_traj` (taille s, graine 1000, `--threads 2`) n'est plus reproduit (taux ASCII `favorite` 0.5567 au lieu de
0.5449) ; avec `torch 2.14.1+cpu` (version de la 2e session), il l'est exactement (0.5449, et T1 0.6924 identique).
Toutes les exécutions de ce dossier utilisent `torch 2.14.1+cpu` :
`pip install --no-cache-dir "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu`.

## Résultats

Voir les sections correspondantes de [`docs/HENRY_JOURNAL.md`](../../docs/HENRY_JOURNAL.md) (étapes 14 et suivantes),
qui citent les chiffres de `followups_tables.md` avec leur interprétation et leurs réserves.
