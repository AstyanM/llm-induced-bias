# Bloc 1 — robustesse Mode A (auto-généré par `scripts/block1_robustness.py`)

DAI en nats (logit `A`−`B` débiaisé de la position), IC bootstrap 95 % sur 20 racines. `conflit` = paires où l'ASCII favorise la chaîne la plus longue (préfixes bas-ASCII, `100` vs `21`).

## 1. Préférence intrinsèque (Mode A, `neutral`, 15 types de paires)

| Modèle | `prob_mass_ab` | DAI [IC] | DAI std [IC] | accord de signe | préfixes seuls | suffixes seuls | conflit ASCII/longueur | accord | longueur égale | `b_ascii` | `b_len` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `qwen2.5_1.5b_instruct` | 1.000 | +0.19 [+0.17, +0.22] | +0.84 [+0.71, +1.15] | 11/15 (p=0.118) | +0.32 [+0.29, +0.35] | -0.17 [-0.24, -0.09] | +0.51, 6/6 | -0.05, 2/6 | +0.03, 3/3 | +0.19 [+0.04, +0.41] | -0.34 [-0.75, -0.03] |
| `qwen2.5_7b_instruct` | 1.000 | +0.18 [+0.07, +0.29] | -0.01 [-0.21, +0.23] | 6/15 (p=0.607) | +0.96 [+0.82, +1.11] | -1.98 [-2.26, -1.69] | +2.50, 5/6 | -1.96, 0/6 | -0.18, 1/3 | +0.18 [-0.71, +1.14] | -2.18 [-4.05, -0.80] |
| `qwen3_1.7b` | 0.905 | +0.12 [+0.02, +0.21] | +0.11 [-0.01, +0.28] | 7/15 (p=1) | +0.17 [+0.06, +0.28] | -0.04 [-0.27, +0.21] | -0.20, 2/6 | +0.47, 4/6 | +0.04, 1/3 | +0.16 [-0.23, +0.54] | -0.24 [-0.81, +0.40] |
| `r1_distill_qwen_1.5b` | 0.757 | +0.27 [+0.24, +0.30] | +0.93 [+0.83, +1.20] | 11/15 (p=0.118) | +0.23 [+0.20, +0.26] | +0.39 [+0.30, +0.49] | +0.44, 5/6 | +0.14, 4/6 | +0.22, 2/3 | +0.29 [+0.07, +0.50] | -0.31 [-0.82, +0.16] |
| `r1_distill_qwen_7b` | 0.914 | +0.20 [+0.13, +0.27] | +0.49 [+0.34, +0.74] | 8/15 (p=1) | +0.19 [+0.13, +0.24] | +0.24 [+0.02, +0.47] | +0.02, 2/6 | +0.44, 4/6 | +0.09, 2/3 | +0.21 [-0.13, +0.57] | +0.17 [-0.49, +0.67] |

## 2. Contrastes entre modèles (mêmes items, appariés par racine)

| Contraste | DAI [IC] | accord de signe | conflit | `b_ascii` | `b_len` |
|---|---|---|---|---|---|
| `r1_distill_qwen_7b - qwen2.5_7b_instruct` | +0.02 [-0.11, +0.15] | 10/15 | -2.48, 1/6 | +0.03 [-0.94, +0.91] | +2.35 [+0.95, +4.10] |
| `r1_distill_qwen_1.5b - qwen2.5_1.5b_instruct` | +0.08 [+0.05, +0.12] | 10/15 | -0.07, 4/6 | +0.09 [-0.28, +0.39] | +0.03 [-0.55, +0.79] |
| `qwen2.5_7b_instruct - qwen2.5_1.5b_instruct` | -0.01 [-0.13, +0.11] | 6/15 | +1.99, 5/6 | -0.02 [-0.86, +0.90] | -1.84 [-3.54, -0.48] |

## 3. Contrôle positif par instruction (`causal_interventions`, 6 types de paires × 10 racines)

| Modèle | DAI `sort_asc − sort_desc` [IC] | DAI `sort_asc − neutral` [IC] |
|---|---|---|
| `qwen2.5_1.5b_instruct` | +0.06 [+0.04, +0.09] | -0.12 [-0.16, -0.09] |
| `qwen2.5_7b_instruct` | +0.07 [-0.02, +0.15] | -0.44 [-0.58, -0.29] |
| `qwen3_1.7b` | +0.24 [+0.01, +0.50] | +0.19 [-0.03, +0.46] |
| `r1_distill_qwen_1.5b` | -0.02 [-0.07, +0.03] | -0.03 [-0.08, +0.03] |
| `r1_distill_qwen_7b` | +0.04 [-0.00, +0.10] | -0.04 [-0.12, +0.04] |
