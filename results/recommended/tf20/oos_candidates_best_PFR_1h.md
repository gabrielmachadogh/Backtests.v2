# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0350409 | 44 | 47,7% | 0,9% | -0.0455 | 0.0170 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0350409 AND slope_strength low80@0.26596 | 40 | 47,5% | 0,6% | -0.0500 | 0.0125 |
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.22568 | 47 | 46,8% | -0,1% | -0.0638 | -0.0013 |
| RR1_volz_high50 | 1 | vol_z high50@-0.234643 | 56 | 42,9% | -4,0% | -0.1429 | -0.0804 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.19923 | 47 | 46,8% | 3,8% | 0.1702 | 0.0949 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0371925 AND slope_strength low80@0.26596 | 38 | 42,1% | -0,9% | 0.0526 | -0.0226 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0371925 | 42 | 40,5% | -2,5% | 0.0119 | -0.0634 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.237565 | 54 | 37,0% | -6,0% | -0.0741 | -0.1493 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@59.9756 AND pullback_from_new_high_atr low50@1.04024 | 43 | 46,5% | 9,8% | 0.3953 | 0.2953 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04024 | 51 | 45,1% | 8,4% | 0.3529 | 0.2529 |
| RR2_rsi_high60 | 1 | rsi high60@59.9756 | 59 | 42,4% | 5,7% | 0.2712 | 0.1712 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 53 | 41,5% | 4,8% | 0.2453 | 0.1453 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0372324 | 40 | 37,5% | 0,8% | 0.1250 | 0.0250 |
| RR2_volz_high50 | 1 | vol_z high50@-0.248559 | 52 | 34,6% | -2,1% | 0.0385 | -0.0615 |

