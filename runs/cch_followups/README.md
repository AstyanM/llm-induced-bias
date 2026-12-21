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
python -m cch_lab.followups run --group scaling_traj     --seeds 0-4  --threads 2   # taille l : plusieurs heures / graine
python -m cch_lab.followups aggregate
```

**Reproductibilité bit à bit :** les résultats dépendent du nombre de fils `torch` (`--threads`) : l'ordre des
réductions flottantes change le SFT, et l'entraînement amplifie ces écarts. Avec le même `--threads`, deux exécutions
donnent exactement les mêmes nombres (vérifié : `Base_SFT` et `T1` identiques entre les groupes `mitigation` et
`mitigation_noise`, tous deux à `--threads 2`). Le groupe `mitigation2` a été lancé à `--threads 1` : il a donc son
propre SFT et ne se compare qu'à son propre `T1_Canonical`.

## Résultats

Voir les sections correspondantes de [`docs/HENRY_JOURNAL.md`](../../docs/HENRY_JOURNAL.md) (étapes 14 et suivantes),
qui citent les chiffres de `followups_tables.md` avec leur interprétation et leurs réserves.
