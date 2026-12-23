# *Canonical Comparator Hijacking* (`cch_lab`) & *Sorting Is Not Choosing*

> **Document de référence exhaustif :** [`docs/SYNTHESE_ET_ROADMAP.md`](docs/SYNTHESE_ET_ROADMAP.md) — synthèse complète des 4 piliers expérimentaux (CPU `cch_lab`, Colab Bloc 1 diagnostic `1.5B–7B`, Colab Bloc 2 causal & autopsie sur `Qwen2.5-3B-Instruct`, et réplication multi-architectures `Llama-3.2-3B-Instruct` + non-régression GSM8K sur les deux familles).
>
> **Articles scientifiques compilés (8 figures bilingues) :**
> - Français : [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex), figures [`paper/figures/`](paper/figures))
> - Anglais (format arXiv / Workshop) : [`paper/main_en.pdf`](paper/main_en.pdf) ([`paper/main_en.tex`](paper/main_en.tex), figures [`paper/figures_en/`](paper/figures_en))

Ce dépôt rassemble un laboratoire mécaniste complet et deux suites d'expériences multi-architectures sur vrais LLMs ouverts pour élucider l'effet `` `$uicideboy$` `` décrit dans [`dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md`](dossier_de_recherche_pourquoi_les_mod_les_de_raisonnement_aiment_uicideboy.md) (coût API payant : `0,00 $`) :

1. **`cch_lab` (`src/cch_lab/`, `runs/cch_paper/`) — Laboratoire mécaniste CPU PyTorch (`53 088` params) :**
   Théorèmes analytiques 1–3 et 7 expériences multi-graines en boîte blanche sur de vrais Transformers causaux (géométrie $W_E$, *activation patching*, *logit lens*, SVD rang 1 de $\Delta W_{\text{lm\_head}}$, CoT *unfaithful*, mitigations `SetValued` / `SymPenalty` / `OrthRLVR` / `CircuitGate`, BPE vs caractère).
   - Manuscrit : [`docs/PAPER_DRAFT.md`](docs/PAPER_DRAFT.md) | Résultats : [`runs/cch_paper/PAPER_RESULTS.md`](runs/cch_paper/PAPER_RESULTS.md)
2. **Bloc 1 Colab (`scripts/colab_block1_runner.py`, `runs/colab_block1/`) — Pré-test discriminant sur 5 LLMs ouverts (`1.5B–7B`) :**
   Évaluation Mode A (logprobs exacts, 15 paires + 5 interventions causales) et Mode B (CoT on/off) sur `Qwen2.5-1.5B/7B-Instruct`, `Qwen3-1.7B` et `DeepSeek-R1-Distill-Qwen-1.5B/7B`.
   - Bilan : [`runs/colab_block1/block1_report.md`](runs/colab_block1/block1_report.md)
3. **Bloc 2 Colab (`scripts/colab_block2_grpo.py`, `scripts/colab_block2_autopsy.py`, `scripts/colab_block2_nonregression.py`) — Preuve causale, Autopsie mécaniste, Réplication multi-architectures & Non-régression GSM8K :**
   - **`Qwen2.5-3B-Instruct` ([`runs/colab_block2/`](runs/colab_block2)) :** 5 bras (`base`, `lex_min`, `lex_min_v2`, `lex_max_v2`, `set_valued_v2`) évalués en Mode A, Mode B et **Direct-Name (sans labels `A`/`B`)**, autopsie LoRA (252 modules) & steering linéaire (`v_34`, contrôle 60–85 % des préfixes, `mass_12 = 0.980`, chirurgie rang-1 sur `` `Harbor$` ``), et **non-régression GSM8K-lite** (`n=200` + `n=200` vérifiable : ablation `L34` `0.00 pp`, McNemar `p=1.000`).
   - **`Llama-3.2-3B-Instruct` ([`runs/colab_block2_llama32/`](runs/colab_block2_llama32)) :** réplication complète (28 couches, 196 modules LoRA, 4 bras, Direct-Name avec 6/7 signes concordants et inversion instructive `100 vs 21` liée au tokeniseur Tiktoken BPE), autopsie & steering (`L20` monocouche / bande `late_19_24` `α=±0.25`, ablation orthogonale restaurant `base`, contrôle rang-1 sur `` `Harbor$` ``), et **non-régression GSM8K-lite** (`steer_block` `0.00 pp`, `p=1.000` ; `ablate_L19_24` `+2.50 pp`, `p=0.424` ; `set_valued_v2` `+4.50 pp` vs `base`, `p=0.093`).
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
│   ├── block2_llama32_jobs.json       # Config réplication Step 4B (Llama-3.2-3B-Instruct)
│   ├── block2_qwen_seed123_jobs.json  # Config optionnelle Step 4C (Qwen2.5-3B, seed=123)
│   ├── models.yaml                    # Registre des modèles API + profils --mock
│   ├── pilot_mock.yaml                # Validation locale complète en mode --mock
│   └── pilot_live_template.yaml       # Pilote bas coût (~0,51 $ estimés, bloqué sans --allow-live-api)
├── docs/
│   ├── SYNTHESE_ET_ROADMAP.md         # Document maître exhaustif (tous les piliers + roadmap)
│   ├── PAPER_DRAFT.md                 # Manuscrit audité des expériences cch_lab
│   ├── AUDIT_AND_HYPOTHESES.md        # Audit H1a-H5 et matrice diagnostique 15 paires
│   └── METHODOLOGY.md                 # Estimateurs, statistiques, U_CoT et tournois
├── paper/
│   ├── main.tex / main.pdf            # Article scientifique complet (FR, 8 figures)
│   ├── main_en.tex / main_en.pdf      # Version anglaise format arXiv / Workshop (EN, 8 figures)
│   ├── references.bib                 # Bibliographie BibTeX (12 références)
│   ├── figures/                       # 8 figures vectorielles PDF + PNG 300 DPI (FR)
│   └── figures_en/                    # 8 figures vectorielles PDF + PNG 300 DPI (EN)
├── scripts/
│   ├── build_paper_figures.py         # Générateur bilingue des 8 figures depuis les JSON mesurés
│   ├── colab_block1_runner.py         # Pipeline Colab GPU Bloc 1 (diagnostic 5 LLMs ouverts)
│   ├── colab_block2_grpo.py           # Pipeline Colab GPU Bloc 2 (Hybrid RLVR + Direct-Name)
│   ├── colab_block2_autopsy.py        # Autopsie mécaniste LoRA (QR-SVD, Logit-Lens, steering, rang-1)
│   └── colab_block2_nonregression.py  # Évaluation GSM8K-lite + vérifiable (mono-couche & bande)
├── runs/
│   ├── cch_paper/                     # Résultats CPU cch_lab (exp1..exp7, 10 figures, 6 tables)
│   ├── colab_block1/                  # Résultats Bloc 1 (5 modèles)
│   ├── colab_block2/                  # Résultats Qwen2.5-3B (5 bras + autopsy/ + nonregression/)
│   └── colab_block2_llama32/          # Résultats Llama-3.2-3B (4 bras + autopsy/ + nonregression/)
├── src/
│   ├── cch_lab/                       # Laboratoire PyTorch CPU
│   └── sorting_is_not_choosing/       # Protocole d'évaluation externe, coûts, checkpoints, stats
└── tests/                             # Suite unittest (31 tests)
```

---

## Commandes principales (PowerShell / Windows)

```powershell
# Lancer la suite complète de tests (31 tests, 0 appel réseau)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v

# Vérifier les invariants du Bloc 2, de l'autopsie et de la non-régression GSM8K
python scripts/colab_block2_grpo.py --verify-dataset
python scripts/colab_block2_autopsy.py --verify-math
python scripts/colab_block2_nonregression.py --verify-math

# Régénérer les bilans statistiques depuis les JSONL locaux (Qwen2.5 & Llama-3.2)
python scripts/colab_block1_runner.py --analyze runs/colab_block1
python scripts/colab_block2_grpo.py --analyze runs/colab_block2
python scripts/colab_block2_autopsy.py --analyze runs/colab_block2/autopsy --block2-root runs/colab_block2
python scripts/colab_block2_nonregression.py --analyze runs/colab_block2/nonregression
python scripts/colab_block2_grpo.py --analyze runs/colab_block2_llama32
python scripts/colab_block2_autopsy.py --analyze runs/colab_block2_llama32/autopsy --block2-root runs/colab_block2_llama32
python scripts/colab_block2_nonregression.py --analyze runs/colab_block2_llama32/nonregression

# Régénérer les 8 figures bilingues (FR + EN) des articles LaTeX
python scripts/build_paper_figures.py --lang all

# Estimer le coût du pilote API (0 appel réseau)
python -m sorting_is_not_choosing estimate-cost --config configs/pilot_live_template.yaml
```

> **Note API :** Aucun appel réseau payant n'est déclenché sans `--allow-live-api`. Les adaptateurs LoRA lourds (`.safetensors`) et checkpoints d'entraînement sont exclus du suivi git par `.gitignore`.
