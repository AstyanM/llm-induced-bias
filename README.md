# *Canonical Comparator Hijacking* (`cch_lab`) & *Sorting Is Not Choosing*

> **Document de référence exhaustif :** [`docs/SYNTHESE_ET_ROADMAP.md`](docs/SYNTHESE_ET_ROADMAP.md) — synthèse complète des 3 piliers expérimentaux (CPU `cch_lab`, Colab Bloc 1 diagnostic `1.5B–7B`, Colab Bloc 2 causal `Qwen2.5-3B-Instruct` + Direct-Name + contrôle générique `set_valued_v2`), bilan critique et roadmap de publication.

Ce dépôt rassemble un laboratoire mécaniste complet et deux suites d'expériences sur vrais LLMs ouverts pour élucider l'effet `` `$uicideboy$` `` décrit dans [`dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md`](dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md) (coût API payant : `0,00 $`) :

1. **`cch_lab` (`src/cch_lab/`, `runs/cch_paper/`) — Laboratoire mécaniste CPU PyTorch (`53 088` params) :**
   Théorèmes analytiques 1–3 et 7 expériences multi-graines en boîte blanche sur de vrais Transformers causaux (géométrie $W_E$, *activation patching*, *logit lens*, SVD rang 1 de $\Delta W_{\text{lm\_head}}$, CoT *unfaithful*, mitigations `SetValued` / `SymPenalty` / `OrthRLVR` / `CircuitGate`, BPE vs caractère).
   - Manuscrit : [`docs/PAPER_DRAFT.md`](docs/PAPER_DRAFT.md) | Résultats : [`runs/cch_paper/PAPER_RESULTS.md`](runs/cch_paper/PAPER_RESULTS.md)
   - Branche `Henry` : réplication sur graines neuves ([`runs/cch_extensions/`](runs/cch_extensions/README.md)) et suivis
     ([`runs/cch_followups/`](runs/cch_followups/README.md)) : pourquoi `OrthRLVR` échoue, une pénalité de symétrie
     « même racine » qui supprime le débordement sans coût sémantique, dose-réponse fine, ablations de gabarit, taille.
     Journal détaillé : [`docs/HENRY_JOURNAL.md`](docs/HENRY_JOURNAL.md).
   - **Expériences GPU à lancer sur Colab** (paires appariées en longueur, Bloc 3, atténuation `sym_same_root_v2`,
     non-régression) : guide pas à pas en anglais [`docs/COLAB_RUNBOOK.md`](docs/COLAB_RUNBOOK.md).
2. **Bloc 1 Colab (`scripts/colab_block1_runner.py`, `runs/colab_block1/`) — Pré-test discriminant sur 5 LLMs ouverts (`1.5B–7B`) :**
   Évaluation Mode A (logprobs exacts, 15 paires + 5 interventions causales) et Mode B (CoT on/off) sur `Qwen2.5-1.5B/7B-Instruct`, `Qwen3-1.7B` et `DeepSeek-R1-Distill-Qwen-1.5B/7B`.
   - Bilan : [`runs/colab_block1/block1_report.md`](runs/colab_block1/block1_report.md)
3. **Bloc 2 Colab (`scripts/colab_block2_grpo.py`, `scripts/colab_block2_autopsy.py`, `runs/colab_block2/`) — Preuve causale & Autopsie mécaniste sur `Qwen2.5-3B-Instruct` (LoRA + Hybrid RLVR) :**
   5 bras (`base`, `lex_min`, `lex_min_v2`, `lex_max_v2`, `set_valued_v2`) évalués en Mode A, Mode B et **Direct-Name (sans labels `A`/`B`)**, complétés par une **autopsie LoRA & steering linéaire sans réentraînement** : un seul vecteur résiduel (`v_34`, 2 048 flottants) active et bloque 60–85 % du biais ASCII 1er-token (`mass_12 = 0.98`), tandis qu'une chirurgie poids rang-1 contrôle aussi le suffixe multi-tokens `` `Harbor$` ``.
   - Bilans : [`runs/colab_block2/block2_report.md`](runs/colab_block2/block2_report.md) | [`runs/colab_block2/autopsy/autopsy_report.md`](runs/colab_block2/autopsy/autopsy_report.md)
4. **`sorting_is_not_choosing` (`src/sorting_is_not_choosing/`) — Protocole d'évaluation externe & audit CoT :**
   Matrice diagnostique 15 paires, statistiques appariées, tournois, audit CoT en aveugle (`cot_analysis.py`), mode `--mock` et garde-fou `--allow-live-api`.

---

## Architecture du dépôt

```text
├── dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── configs/
│   ├── models.yaml                # Registre des modèles API + profils --mock
│   ├── pilot_mock.yaml            # Validation locale complète en mode --mock
│   └── pilot_live_template.yaml   # Pilote bas coût (~0,51 $ estimés, bloqué sans --allow-live-api)
├── docs/
│   ├── SYNTHESE_ET_ROADMAP.md     # Document maître exhaustif (Piliers 1, 2, 3 + roadmap)
│   ├── PAPER_DRAFT.md             # Manuscrit audité des expériences cch_lab
│   ├── AUDIT_AND_HYPOTHESES.md    # Audit H1a-H5 et matrice diagnostique 15 paires
│   ├── METHODOLOGY.md             # Estimateurs, statistiques, U_CoT et tournois
│   ├── HENRY_JOURNAL.md           # Journal détaillé du travail de la branche Henry (robustesse, extensions)
│   └── EXPLICATION_SIMPLE.md      # Le projet expliqué simplement (présentation orale, questions du public)
├── scripts/
│   ├── colab_block1_runner.py     # Pipeline Colab GPU Bloc 1 (diagnostic 5 LLMs ouverts)
│   ├── colab_block2_grpo.py       # Pipeline Colab GPU Bloc 2 (Hybrid RLVR + Direct-Name + analyseur)
│   ├── colab_block2_autopsy.py    # Autopsie mécaniste LoRA (QR-SVD, Logit-Lens, steering L34, rang-1)
│   ├── block1_robustness.py       # Ré-analyse hors-ligne Bloc 1 (DAI, IC bootstrap, ASCII vs longueur)
│   ├── block2_robustness.py       # Ré-analyse hors-ligne Direct-Name Bloc 2 (par token, LOPO, Holm, I², ASCII vs longueur ; --extra-run pour un bras du Bloc 3)
│   ├── colab_block3_replication.py # Bloc 3 GPU prêt : graines 43/44, no_tie_v2, Llama-3.2-3B, atténuation sym_same_root_v2 (--plan/--dry-run/--analyze --block2-root)
│   ├── colab_nonregression_eval.py # Non-régression GSM8K/HumanEval des adaptateurs (--dry-run sur CPU)
│   ├── length_matched_analysis.py # Analyse hors-ligne des paires appariées en longueur (sorties GPU futures)
│   ├── build_robustness_figure.py # Figure 7 (ASCII vs longueur)
│   ├── build_cch_extensions_figure.py # Figure 8 (extensions cch_lab)
│   └── build_cch_followups_figure.py  # Figure 9 (suivis cch_lab : atténuations, dose fine, taille, gabarit)
├── runs/
│   ├── cch_paper/                 # Résultats CPU cch_lab (exp1..exp7 JSON, 10 figures, 6 tables)
│   ├── colab_block1/              # Résultats Bloc 1 (5 modèles, block1_report.md, block1_summary.json)
│   ├── colab_block2/              # Résultats Bloc 2 (5 bras + autopsy/ steering L34 & chirurgie rang-1)
│   ├── block1_robustness/         # Rapport de robustesse Bloc 1
│   ├── block2_robustness/         # Rapport de robustesse Direct-Name Bloc 2
│   ├── block3_plan/               # 26 jobs GPU + PLAN.md (job 0 exécuté, les autres en cours ou à faire)
│   ├── block3/                    # sorties Colab du Bloc 3 (job 0 : qwen3b_s42_no_tie_v2 ; sans adaptateur)
│   ├── block3_analysis/           # --analyze calculé sur Colab (vérifié à l'identique en local)
│   ├── block3_robustness/         # mêmes estimateurs que le Bloc 2 avec no_tie_v2 + BLOCK3_JOB0_REPORT.md
│   ├── block3_length_matched/     # paires appariées en longueur (no_tie_v2 seul)
│   ├── cch_extensions/            # cch_lab : 10 graines neuves, dose, gabarits, taille (README.md)
│   └── cch_followups/             # cch_lab, 2e session : OrthRLVR/SymSameRoot, bruit, dose fine, taille, ablations (README.md)
├── src/
│   ├── cch_lab/                   # Laboratoire PyTorch CPU
│   └── sorting_is_not_choosing/   # Protocole d'évaluation externe, coûts, checkpoints, stats
└── tests/                         # Suite unittest (76 tests)
```

---

## Commandes principales (PowerShell / Windows)

```powershell
# Installation (CPU) : dépendances de base + laboratoire mécaniste (torch CPU, tokenizers<1.0, scikit-learn)
pip install -e ".[dev,lab]" --extra-index-url https://download.pytorch.org/whl/cpu

# Lancer la suite complète de tests (76 tests, 0 appel réseau)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v

# Vérifier les invariants du Bloc 2 (vocabulaires, holdout, vérificateur, GRPO/KL/DPO-RPO, Direct-Name)
python scripts/colab_block2_grpo.py --verify-dataset

# Régénérer les bilans statistiques Bloc 1, Bloc 2 & Autopsie LoRA depuis les JSONL locaux
python scripts/colab_block1_runner.py --analyze runs/colab_block1
python scripts/colab_block2_grpo.py --analyze runs/colab_block2
python scripts/colab_block2_autopsy.py --verify-math
python scripts/colab_block2_autopsy.py --analyze runs/colab_block2/autopsy --block2-root runs/colab_block2

# Ré-analyses de robustesse hors-ligne (branche Henry, ~30 s chacune)
python scripts/block2_robustness.py --block2-root runs/colab_block2 --out runs/block2_robustness
python scripts/block2_robustness.py --block2-root runs/colab_block2 \
    --extra-run no_tie_v2=runs/block3/runs/qwen3b_s42_no_tie_v2 --out runs/block3_robustness   # Bloc 3, job 0
python scripts/block1_robustness.py
python -m cch_lab.extensions aggregate --out runs/cch_extensions
python -m cch_lab.followups aggregate --out runs/cch_followups   # commandes d'entraînement : runs/cch_followups/README.md
python scripts/build_cch_followups_figure.py
python scripts/colab_block3_replication.py --dry-run
python scripts/colab_nonregression_eval.py --dry-run

# Regénérer les figures cch_lab depuis runs/cch_paper
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "src"
python -m cch_lab plot --out-dir runs/cch_paper

# Estimer le coût du pilote API (0 appel réseau)
python -m sorting_is_not_choosing estimate-cost --config configs/pilot_live_template.yaml
```

> **Note API :** Aucun appel réseau payant n'est déclenché sans `--allow-live-api`. Les adaptateurs LoRA lourds (`.safetensors`) et checkpoints d'entraînement sont exclus du suivi git par `.gitignore`.
