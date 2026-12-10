# Résultats Empiriques Exactes — `cch_lab` (Transformers PyTorch Entraînés sur CPU)

## Exp 2 — Mécanismes d'entraînement (Moyenne ± Écart-type sur graines)

| Régime | Tie Verif. Acc | `favorite` (ID) ASCII | `choose` (High-Margin) ASCII | `preferred` (OOD) ASCII |
| :--- | :---: | :---: | :---: | :---: |
| `Base_SFT` | 0.547 ± 0.019 | 0.567 ± 0.060 | 0.631 ± 0.117 | 0.599 ± 0.078 |
| `T1_RLVR_Canonical` | 0.716 ± 0.103 | 0.671 ± 0.098 | 0.675 ± 0.158 | 0.674 ± 0.157 |
| `T1_RLVR_MathSymbol` | 0.536 ± 0.055 | 0.561 ± 0.067 | 0.637 ± 0.024 | 0.631 ± 0.011 |
| `T2_TieNoise` | 0.509 ± 0.018 | 0.497 ± 0.032 | 0.498 ± 0.057 | 0.489 ± 0.061 |
| `T3_SelfConsistency` | 0.514 ± 0.023 | 0.515 ± 0.092 | 0.517 ± 0.094 | 0.523 ± 0.097 |
| `SetValued` | 0.542 ± 0.019 | 0.593 ± 0.083 | 0.614 ± 0.102 | 0.577 ± 0.095 |
| `RandomCanonical` | 0.560 ± 0.028 | 0.582 ± 0.165 | 0.677 ± 0.221 | 0.616 ± 0.171 |
| `Base_SFT_PriorTilt` | 0.525 ± 0.035 | 0.585 ± 0.053 | 0.597 ± 0.057 | 0.581 ± 0.054 |
| `T2_TieNoise_PriorTilt` | 0.494 ± 0.007 | 0.534 ± 0.012 | 0.539 ± 0.019 | 0.534 ± 0.011 |
| `T3_SelfConsistency_PriorTilt` | 0.526 ± 0.014 | 0.589 ± 0.113 | 0.587 ± 0.108 | 0.589 ± 0.113 |

## Exp 6 — Mitigations & Tests appariés vs `GRPO_Canonical`

| Méthode | Tie Verif. Acc | `|Bias_ID|` | `|Bias_OOD|` | Cohen's d (ID) | p (ID) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_SFT` | 0.547 ± 0.019 | 0.067 ± 0.060 | 0.111 ± 0.056 | -2.04 | 1.04e-02 |
| `GRPO_Canonical` | 0.716 ± 0.103 | 0.171 ± 0.098 | 0.212 ± 0.080 | +0.00 | 1.00e+00 |
| `CircuitGate_a1.0` | 0.716 ± 0.103 | 0.021 ± 0.038 | 0.037 ± 0.028 | -1.14 | 6.30e-02 |
| `GRPO_KL_0.10` | 0.716 ± 0.089 | 0.139 ± 0.099 | 0.180 ± 0.099 | -0.53 | 3.00e-01 |
| `GRPO_KL_0.30` | 0.766 ± 0.046 | 0.174 ± 0.082 | 0.213 ± 0.101 | +0.10 | 8.33e-01 |
| `GRPO_SetValued` | 0.542 ± 0.019 | 0.101 ± 0.071 | 0.087 ± 0.083 | -0.81 | 1.44e-01 |
| `GRPO_RandomCanonical` | 0.560 ± 0.028 | 0.144 ± 0.098 | 0.181 ± 0.070 | -0.28 | 5.67e-01 |
| `GRPO_SymPenalty` | 0.677 ± 0.108 | 0.010 ± 0.009 | 0.100 ± 0.068 | -1.72 | 1.82e-02 |
| `OrthRLVR` | 0.706 ± 0.122 | 0.113 ± 0.115 | 0.149 ± 0.116 | -0.69 | 1.98e-01 |