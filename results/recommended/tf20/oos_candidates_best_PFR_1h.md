# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.21383 | 50 | 48,0% | 1,6% | -0.0400 | 0.0322 |
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0361298 | 44 | 47,7% | 1,3% | -0.0455 | 0.0267 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0361298 AND slope_strength low80@0.264887 | 40 | 47,5% | 1,1% | -0.0500 | 0.0222 |
| RR1_volz_high50 | 1 | vol_z high50@-0.229161 | 56 | 42,9% | -3,5% | -0.1429 | -0.0707 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.16953 | 49 | 46,9% | 2,9% | 0.1735 | 0.0713 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0372324 AND slope_strength low80@0.264874 | 38 | 44,7% | 0,7% | 0.1184 | 0.0163 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0372324 | 42 | 42,9% | -1,2% | 0.0714 | -0.0307 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.238376 | 55 | 38,2% | -5,9% | -0.0455 | -0.1476 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@59.9618 AND pullback_from_new_high_atr low50@1.04024 | 45 | 44,4% | 7,1% | 0.3333 | 0.2125 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04024 | 52 | 44,2% | 6,9% | 0.3269 | 0.2060 |
| RR2_rsi_high60 | 1 | rsi high60@59.9618 | 60 | 41,7% | 4,3% | 0.2500 | 0.1291 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 53 | 41,5% | 4,1% | 0.2453 | 0.1244 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0372324 | 41 | 39,0% | 1,7% | 0.1707 | 0.0499 |
| RR2_volz_high50 | 1 | vol_z high50@-0.257315 | 55 | 34,5% | -2,8% | 0.0364 | -0.0845 |

