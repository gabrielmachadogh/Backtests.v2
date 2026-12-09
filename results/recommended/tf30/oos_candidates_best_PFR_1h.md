# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_ret3_high50__AND__bodypct_high60 | 2 | ret_3_pct high50@0.0338931 AND body_pct high60@0.181385 | 47 | 53,2% | 6,0% | 0.0638 | 0.1194 |
| RR1_ret3_high50__AND__clv_high60 | 2 | ret_3_pct high50@0.0338931 AND clv high60@0.825758 | 47 | 51,1% | 3,8% | 0.0213 | 0.0768 |
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0338931 | 70 | 50,0% | 2,8% | 0.0000 | 0.0556 |
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.24667 | 71 | 49,3% | 2,1% | -0.0141 | 0.0415 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0338931 AND slope_strength low80@0.271349 | 61 | 49,2% | 2,0% | -0.0164 | 0.0392 |
| RR1_volz_high50 | 1 | vol_z high50@-0.238376 | 81 | 45,7% | -1,5% | -0.0864 | -0.0309 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.24209 | 68 | 45,6% | 5,3% | 0.1397 | 0.1325 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0350147 AND slope_strength low80@0.271278 | 58 | 43,1% | 2,8% | 0.0776 | 0.0704 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0350147 | 67 | 40,3% | 0,0% | 0.0075 | 0.0003 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.275492 | 85 | 36,5% | -3,8% | -0.0882 | -0.0954 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@59.9953 AND pullback_from_new_high_atr low50@1.04913 | 61 | 45,9% | 11,1% | 0.3770 | 0.3326 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04913 | 77 | 42,9% | 8,0% | 0.2857 | 0.2413 |
| RR2_rsi_high60 | 1 | rsi high60@59.9953 | 85 | 42,4% | 7,5% | 0.2706 | 0.2261 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 85 | 40,0% | 5,2% | 0.2000 | 0.1556 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0327714 | 66 | 36,4% | 1,5% | 0.0909 | 0.0465 |
| RR2_volz_high50 | 1 | vol_z high50@-0.286689 | 82 | 31,7% | -3,1% | -0.0488 | -0.0932 |

