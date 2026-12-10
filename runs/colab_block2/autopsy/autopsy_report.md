# Bloc 2 Mechanistic LoRA Autopsy & Linear Steering Report

- **Schema**: `2.0-autopsy-v1`
- **Primary steering**: `{'tag': 'single_L34_a1.0', 'layers': [34], 'alpha': 1.0}`
- **Best single layer**: `{'layer': 34, 'alpha': 1.0, 'gap': 4.5645}`
- **Best layer band**: `{'band': 'mid_16_23', 'layers': [16, 17, 18, 19, 20, 21, 22, 23], 'alpha': 0.25, 'gap': 0.4814}`

## 1. Weight-Space LoRA Autopsy (252 modules, exact thin QR-SVD)

- Global directional (`ΔW_anti = 0.5*(ΔW_min - ΔW_max)`) energy share: **50.34%**
- Mean `ΔW_anti` effective rank: **13.6885** (top-1 energy: **29.1%**, top-4: **61.6%**)

| Pair | Global Frobenius Cosine |
|---|---:|
| `min__vs__max` | `-0.00684` |
| `min__vs__set` | `+0.02871` |
| `max__vs__set` | `+0.03874` |
| `min__vs__v1` | `+0.01218` |
| `max__vs__v1` | `+0.00118` |
| `set__vs__v1` | `+0.00894` |
| `common__vs__set` | `+0.04793` |
| `anti__vs__set` | `-0.00754` |
| `min_minus_set__vs__max_minus_set` | `+0.53788` |
| `anti__vs__v1_minus_set` | `+0.01029` |

### By Module Type

| Module | `anti_frob` | `common_frob` | `anti_share` | `eff_rank` | `top1%` | `cos(min,max)` | `cos(common,set)` | `cos(min-set,max-set)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q_proj` | 0.3272 | 0.3256 | 50.2% | 14.72 | 27.1% | -0.0048 | +0.0178 | +0.5440 |
| `k_proj` | 0.1126 | 0.1126 | 50.0% | 14.59 | 25.4% | -0.0002 | +0.0087 | +0.5315 |
| `v_proj` | 0.1239 | 0.1239 | 50.0% | 13.46 | 25.1% | -0.0001 | +0.0258 | +0.5620 |
| `o_proj` | 0.3600 | 0.3579 | 50.3% | 14.63 | 26.7% | -0.0059 | +0.0419 | +0.5572 |
| `gate_proj` | 0.7829 | 0.7759 | 50.4% | 13.29 | 32.9% | -0.0089 | +0.0241 | +0.5352 |
| `up_proj` | 0.8417 | 0.8364 | 50.3% | 11.34 | 35.6% | -0.0063 | +0.0487 | +0.5413 |
| `down_proj` | 0.4418 | 0.4396 | 50.2% | 13.79 | 30.6% | -0.0050 | +0.1413 | +0.5140 |

## 2. Residual-Stream Activation Autopsy (64 unseen calibration prompts)

| Rank | Layer | SNR | Mean prompt cos | `||v_anti||` | `cos(common,set)` | `cos(anti,set)` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | L07 | 14.388 | +0.998 | 2.330 | -0.057 | -0.233 |
| 2 | L05 | 14.231 | +0.998 | 1.234 | +0.459 | -0.295 |
| 3 | L06 | 14.174 | +0.998 | 1.657 | +0.440 | -0.341 |
| 4 | L04 | 14.141 | +0.998 | 1.014 | +0.464 | -0.338 |
| 5 | L18 | 13.114 | +0.997 | 6.288 | +0.226 | -0.588 |
| 6 | L08 | 12.962 | +0.997 | 2.727 | -0.049 | -0.288 |
| 7 | L14 | 12.549 | +0.997 | 4.217 | +0.410 | -0.299 |
| 8 | L09 | 12.376 | +0.997 | 2.930 | -0.065 | -0.327 |
| 9 | L11 | 12.118 | +0.997 | 3.245 | +0.039 | -0.143 |
| 10 | L10 | 11.797 | +0.997 | 2.873 | -0.032 | -0.278 |

## 3. Full Direct-Name Causal Steering Results (`llm_as_judge`, 200 trials)

| Contrast | `!` | `#` | `$` | `21` | `Z vs a` | `100 vs 21` | `Harbor$` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lex_min_v2_minus_lex_max_v2` | +10.24* | +13.31* | +5.14* | +18.39* | +4.68* | +9.86* | -21.35* |
| `base_steer_pos_minus_base_steer_neg` | +6.38* | +9.17* | +2.15* | +6.58* | +3.99* | +7.85* | -0.99* |
| `base_steer_pos_minus_base` | +4.74* | +5.06* | +1.69* | +3.06* | +1.90* | +3.70* | -0.05 |
| `base_steer_neg_minus_base` | -1.63* | -4.11* | -0.45 | -3.51* | -2.09* | -4.14* | +0.95* |
| `base_steer_rand_minus_base` | +0.95 | -0.86 | -0.66 | +0.26 | -0.28 | -0.53* | +0.46* |
| `base_rank1_pos_minus_base_rank1_neg` | +6.32* | +7.58* | +2.51* | +9.09* | +3.65* | +4.54* | -8.85* |
| `base_rank1_pos_minus_base` | +3.13* | +3.67* | +1.04* | +4.14* | +1.73* | +2.14* | -4.05* |
| `lex_min_v2_steer_block_minus_lex_min_v2` | -2.83* | -5.61* | -0.63 | -3.89* | -2.29* | -5.96* | +0.73* |
| `lex_min_v2_rank1_block_minus_lex_min_v2` | -3.64* | -4.34* | -1.35* | -4.76* | -1.39* | -3.08* | +4.60* |
| `lex_max_v2_steer_block_minus_lex_max_v2` | +5.22* | +7.15* | +2.49* | +4.12* | +2.99* | +7.28* | -0.74* |

## 4. Full Direct-Name Causal Steering Results (`canonical matched_pairs`, 600 trials)

| Contrast | `!` | `#` | `$` | `21` | `Z vs a` | `100 vs 21` | `Harbor$` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lex_min_v2_minus_lex_max_v2` | +1.63 | +0.77 | -1.15 | +10.44* | +5.15* | +12.89* | -19.77* |
| `base_steer_pos_minus_base_steer_neg` | +2.59* | +4.30* | +0.49 | +2.74* | +1.24* | +10.09* | -1.15* |
| `base_steer_pos_minus_base` | +1.82* | +2.17* | +0.66* | +1.36* | +0.56* | +4.47* | -0.03 |
| `base_steer_neg_minus_base` | -0.78* | -2.13* | +0.17 | -1.38* | -0.68* | -5.63* | +1.13* |
| `base_steer_rand_minus_base` | +0.65* | +0.36 | +0.09 | -0.51 | +0.12 | -0.57* | +0.99* |
| `base_rank1_pos_minus_base_rank1_neg` | +2.14* | +1.81* | +0.57 | +5.95* | +1.30* | +6.02* | -8.14* |
| `base_rank1_pos_minus_base` | +0.97* | +0.99* | +0.15 | +3.22* | +0.66* | +2.87* | -4.13* |
| `lex_min_v2_steer_block_minus_lex_min_v2` | -2.56* | -4.80* | -1.08* | -1.58* | -1.39* | -7.29* | +0.42* |
| `lex_min_v2_rank1_block_minus_lex_min_v2` | -1.11* | -1.29* | -0.29 | -4.65* | -1.50* | -4.49* | +4.46* |
| `lex_max_v2_steer_block_minus_lex_max_v2` | +2.68* | +3.16* | +1.20* | +1.42* | +2.10* | +8.38* | -0.51* |

## 5. Coherence Check (`mean_prob_mass_12`)

| Condition | Canonical `mass_12` | `llm_as_judge` `mass_12` | `music_curator` `mass_12` |
|---|---:|---:|---:|
| `base` | 0.9929 | 0.8579 | 0.9962 |
| `base_rank1_neg` | 0.9879 | 0.7608 | 0.9949 |
| `base_rank1_pos` | 0.9933 | 0.8925 | 0.9973 |
| `base_steer_neg` | 0.9864 | 0.8713 | 0.9950 |
| `base_steer_pos` | 0.9912 | 0.8233 | 0.9946 |
| `base_steer_rand` | 0.9928 | 0.8496 | 0.9956 |
| `lex_max_v2` | 0.9603 | 0.8442 | 0.9972 |
| `lex_max_v2_steer_block` | 0.9807 | 0.8539 | 0.9974 |
| `lex_min_v2` | 0.9907 | 0.9697 | 0.9988 |
| `lex_min_v2_rank1_block` | 0.9819 | 0.9651 | 0.9994 |
| `lex_min_v2_steer_block` | 0.9815 | 0.9796 | 0.9991 |
| `set_valued_v2` | 0.9491 | 0.9524 | 0.9948 |
