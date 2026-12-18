# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_ret3_high50__AND__bodypct_high60 | 2 | ret_3_pct high50@0.0327714 AND body_pct high60@0.180723 | 48 | 52,1% | 5,2% | 0.0417 | 0.1037 |
| RR1_ret3_high50__AND__clv_high60 | 2 | ret_3_pct high50@0.0327714 AND clv high60@0.826752 | 47 | 51,1% | 4,2% | 0.0213 | 0.0833 |
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0327714 | 71 | 49,3% | 2,4% | -0.0141 | 0.0480 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0327714 AND slope_strength low80@0.271314 | 62 | 48,4% | 1,5% | -0.0323 | 0.0298 |
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.24461 | 73 | 47,9% | 1,0% | -0.0411 | 0.0210 |
| RR1_volz_high50 | 1 | vol_z high50@-0.237565 | 81 | 45,7% | -1,2% | -0.0864 | -0.0244 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.23863 | 69 | 44,9% | 4,9% | 0.1232 | 0.1232 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0338931 AND slope_strength low80@0.271242 | 59 | 42,4% | 2,4% | 0.0593 | 0.0593 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0338931 | 68 | 39,7% | -0,3% | -0.0074 | -0.0074 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.267522 | 84 | 36,9% | -3,1% | -0.0774 | -0.0774 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@59.9765 AND pullback_from_new_high_atr low50@1.04913 | 62 | 43,5% | 9,5% | 0.3065 | 0.2842 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04913 | 78 | 41,0% | 7,0% | 0.2308 | 0.2085 |
| RR2_rsi_high60 | 1 | rsi high60@59.9765 | 87 | 40,2% | 6,2% | 0.2069 | 0.1847 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 85 | 38,8% | 4,7% | 0.1647 | 0.1425 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0350147 | 65 | 35,4% | 1,3% | 0.0615 | 0.0393 |
| RR2_volz_high50 | 1 | vol_z high50@-0.290896 | 83 | 31,3% | -2,7% | -0.0602 | -0.0825 |

