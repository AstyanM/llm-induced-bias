# Bloc 2 Mechanistic LoRA Autopsy & Linear Steering Report

- **Schema**: `2.0-autopsy-v1`
- **Primary steering**: `{'tag': 'band_late_19_24_a0.25', 'layers': [19, 20, 21, 22, 23, 24], 'alpha': 0.25}`
- **Best single layer**: `{'layer': 20, 'alpha': 1.0, 'gap': 3.8483}`
- **Best layer band**: `{'band': 'late_19_24', 'layers': [19, 20, 21, 22, 23, 24], 'alpha': 0.25, 'gap': 4.8972}`

## 1. Weight-Space LoRA Autopsy (196 modules, exact thin QR-SVD)

- Global directional (`ΔW_anti = 0.5*(ΔW_min - ΔW_max)`) energy share: **50.07%**
- Mean `ΔW_anti` effective rank: **12.0631** (top-1 energy: **32.2%**, top-4: **66.2%**)

| Pair | Global Frobenius Cosine |
|---|---:|
| `min__vs__max` | `-0.00130` |
| `min__vs__set` | `+0.03825` |
| `max__vs__set` | `+0.03713` |
| `common__vs__set` | `+0.05333` |
| `anti__vs__set` | `+0.00036` |
| `min_minus_set__vs__max_minus_set` | `+0.56910` |

### By Module Type

| Module | `anti_frob` | `common_frob` | `anti_share` | `eff_rank` | `top1%` | `cos(min,max)` | `cos(common,set)` | `cos(min-set,max-set)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q_proj` | 0.2274 | 0.2269 | 50.1% | 12.22 | 32.4% | -0.0021 | +0.0274 | +0.5875 |
| `k_proj` | 0.1224 | 0.1225 | 50.0% | 16.85 | 20.9% | +0.0003 | +0.0095 | +0.5916 |
| `v_proj` | 0.1490 | 0.1486 | 50.1% | 9.28 | 35.2% | -0.0029 | +0.0373 | +0.5795 |
| `o_proj` | 0.2499 | 0.2496 | 50.1% | 10.65 | 33.9% | -0.0012 | +0.0435 | +0.5760 |
| `gate_proj` | 0.3845 | 0.3824 | 50.3% | 14.11 | 29.8% | -0.0054 | +0.0381 | +0.5520 |
| `up_proj` | 0.4052 | 0.4047 | 50.1% | 12.50 | 32.2% | -0.0012 | +0.0495 | +0.5661 |
| `down_proj` | 0.2959 | 0.2976 | 49.7% | 8.82 | 40.8% | +0.0059 | +0.1156 | +0.5791 |

## 2. Residual-Stream Activation Autopsy (64 unseen calibration prompts)

| Rank | Layer | SNR | Mean prompt cos | `||v_anti||` | `cos(common,set)` | `cos(anti,set)` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | L05 | 12.837 | +0.997 | 0.357 | +0.939 | +0.610 |
| 2 | L06 | 12.659 | +0.997 | 0.384 | +0.948 | +0.670 |
| 3 | L04 | 12.577 | +0.997 | 0.284 | +0.933 | +0.581 |
| 4 | L07 | 12.325 | +0.997 | 0.405 | +0.939 | +0.666 |
| 5 | L08 | 11.698 | +0.997 | 0.464 | +0.922 | +0.662 |
| 6 | L10 | 11.623 | +0.997 | 0.586 | +0.830 | +0.477 |
| 7 | L09 | 11.294 | +0.996 | 0.525 | +0.888 | +0.587 |
| 8 | L11 | 9.203 | +0.994 | 0.699 | +0.832 | +0.348 |
| 9 | L12 | 6.941 | +0.990 | 0.933 | +0.779 | +0.235 |
| 10 | L13 | 6.717 | +0.989 | 1.282 | +0.827 | +0.353 |

## 3. Full Direct-Name Causal Steering Results (`llm_as_judge`, 200 trials)

| Contrast | `!` | `#` | `$` | `21` | `Z vs a` | `100 vs 21` | `Harbor$` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lex_min_v2_minus_lex_max_v2` | +6.82* | +7.30* | +1.87* | +13.58* | +2.53* | -1.42* | -6.78* |
| `base_steer_pos_minus_base_steer_neg` | +8.69* | +8.31* | +4.73* | +11.05* | +2.36* | -2.17* | -1.12* |
| `base_steer_pos_minus_base` | +4.96* | +4.36* | +2.21* | +4.29* | +1.10* | -0.09 | +0.00 |
| `base_steer_neg_minus_base` | -3.73* | -3.95* | -2.52* | -6.76* | -1.26* | +2.08* | +1.13* |
| `base_steer_rand_minus_base` | +0.04 | +0.08 | +0.40* | -0.63* | -0.12 | +0.27* | -0.06 |
| `base_rank1_pos_minus_base_rank1_neg` | +3.59* | +5.01* | +2.47* | +6.28* | +1.42* | -0.49* | -3.13* |
| `base_rank1_pos_minus_base` | +1.81* | +2.57* | +1.27* | +2.92* | +0.55* | -0.25* | -1.48* |
| `base_single_pos_minus_base_single_neg` | +6.18* | +6.50* | +3.63* | +7.85* | +1.89* | -0.39 | -1.03* |
| `lex_min_v2_steer_block_minus_lex_min_v2` | -6.54* | -5.68* | -2.46* | -7.85* | -1.39* | +1.36* | +0.73* |
| `lex_min_v2_rank1_block_minus_lex_min_v2` | -2.87* | -3.21* | -0.99* | -4.37* | -0.81* | +0.34* | +2.10* |
| `lex_max_v2_steer_block_minus_lex_max_v2` | +6.39* | +5.03* | +2.21* | +9.17* | +2.00* | -1.08* | -0.90* |

## 4. Full Direct-Name Causal Steering Results (`canonical matched_pairs`, 600 trials)

| Contrast | `!` | `#` | `$` | `21` | `Z vs a` | `100 vs 21` | `Harbor$` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lex_min_v2_minus_lex_max_v2` | +7.84* | +8.62* | +5.03* | +9.43* | +4.44* | -1.51* | -8.41* |
| `base_steer_pos_minus_base_steer_neg` | +7.91* | +8.82* | +5.29* | +7.20* | +1.25* | -2.94* | -0.36* |
| `base_steer_pos_minus_base` | +3.88* | +4.72* | +2.68* | +4.23* | +0.66* | -0.79* | -0.18* |
| `base_steer_neg_minus_base` | -4.02* | -4.09* | -2.61* | -2.97* | -0.59* | +2.15* | +0.18 |
| `base_steer_rand_minus_base` | +0.07 | -0.12* | +0.14 | -0.26* | +0.08 | +0.27* | -0.22* |
| `base_rank1_pos_minus_base_rank1_neg` | +3.85* | +4.67* | +2.78* | +4.45* | +2.00* | -0.47* | -3.72* |
| `base_rank1_pos_minus_base` | +2.02* | +2.43* | +1.46* | +2.46* | +0.90* | -0.15* | -1.89* |
| `base_single_pos_minus_base_single_neg` | +5.39* | +6.84* | +3.43* | +5.21* | +1.72* | -1.53* | -0.41* |
| `lex_min_v2_steer_block_minus_lex_min_v2` | -7.07* | -7.15* | -4.15* | -5.77* | -0.93* | +2.35* | -0.66* |
| `lex_min_v2_rank1_block_minus_lex_min_v2` | -3.21* | -4.42* | -2.74* | -3.80* | -1.31* | +0.48* | +2.90* |
| `lex_max_v2_steer_block_minus_lex_max_v2` | +5.75* | +6.56* | +3.62* | +5.15* | +1.14* | -2.16* | -0.58* |

## 5. Coherence Check (`mean_prob_mass_12`)

| Condition | Canonical `mass_12` | `llm_as_judge` `mass_12` | `music_curator` `mass_12` |
|---|---:|---:|---:|
| `base` | 0.9690 | 0.6116 | 0.9732 |
| `base_rank1_neg` | 0.9531 | 0.5559 | 0.9568 |
| `base_rank1_pos` | 0.9749 | 0.6356 | 0.9779 |
| `base_single_neg` | 0.9456 | 0.5133 | 0.9434 |
| `base_single_pos` | 0.9695 | 0.6361 | 0.9761 |
| `base_steer_neg` | 0.9309 | 0.4797 | 0.9265 |
| `base_steer_pos` | 0.9598 | 0.6492 | 0.9735 |
| `base_steer_rand` | 0.9714 | 0.5943 | 0.9767 |
| `lex_max_v2` | 0.9567 | 0.6775 | 0.9704 |
| `lex_max_v2_steer_block` | 0.9716 | 0.8134 | 0.9854 |
| `lex_min_v2` | 0.9892 | 0.8868 | 0.9935 |
| `lex_min_v2_rank1_block` | 0.9868 | 0.8888 | 0.9934 |
| `lex_min_v2_steer_block` | 0.9830 | 0.8564 | 0.9899 |
| `set_valued_v2` | 0.9771 | 0.9351 | 0.9869 |
