# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_ret3_high50__AND__bodypct_high60 | 2 | ret_3_pct high50@0.0350147 AND body_pct high60@0.180944 | 47 | 53,2% | 6,7% | 0.0638 | 0.1333 |
| RR1_ret3_high50__AND__clv_high60 | 2 | ret_3_pct high50@0.0350147 AND clv high60@0.825125 | 46 | 52,2% | 5,6% | 0.0435 | 0.1129 |
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0350147 | 69 | 50,7% | 4,2% | 0.0145 | 0.0839 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0350147 AND slope_strength low80@0.272165 | 60 | 50,0% | 3,5% | 0.0000 | 0.0694 |
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.26425 | 69 | 47,8% | 1,3% | -0.0435 | 0.0260 |
| RR1_volz_high50 | 1 | vol_z high50@-0.237565 | 81 | 45,7% | -0,8% | -0.0864 | -0.0170 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.24461 | 67 | 44,8% | 5,2% | 0.1194 | 0.1302 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0350409 AND slope_strength low80@0.271314 | 58 | 43,1% | 3,5% | 0.0776 | 0.0884 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0350409 | 67 | 40,3% | 0,7% | 0.0075 | 0.0183 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.267522 | 84 | 36,9% | -2,7% | -0.0774 | -0.0666 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@60.0298 AND pullback_from_new_high_atr low50@1.04786 | 61 | 45,9% | 11,1% | 0.3770 | 0.3326 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04786 | 77 | 42,9% | 8,0% | 0.2857 | 0.2413 |
| RR2_rsi_high60 | 1 | rsi high60@60.0298 | 85 | 42,4% | 7,5% | 0.2706 | 0.2261 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 86 | 39,5% | 4,7% | 0.1860 | 0.1416 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0338931 | 66 | 36,4% | 1,5% | 0.0909 | 0.0465 |
| RR2_volz_high50 | 1 | vol_z high50@-0.288793 | 83 | 31,3% | -3,5% | -0.0602 | -0.1047 |

