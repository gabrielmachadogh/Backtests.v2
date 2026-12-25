# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_ret3_high50__AND__bodypct_high60 | 2 | ret_3_pct high50@0.0338931 AND body_pct high60@0.17991 | 50 | 54,0% | 6,7% | 0.0800 | 0.1348 |
| RR1_ret3_high50__AND__clv_high60 | 2 | ret_3_pct high50@0.0338931 AND clv high60@0.827747 | 47 | 51,1% | 3,8% | 0.0213 | 0.0761 |
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0338931 | 72 | 50,0% | 2,7% | 0.0000 | 0.0548 |
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.24209 | 75 | 49,3% | 2,1% | -0.0133 | 0.0415 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0338931 AND slope_strength low80@0.271278 | 62 | 48,4% | 1,1% | -0.0323 | 0.0225 |
| RR1_volz_high50 | 1 | vol_z high50@-0.238376 | 83 | 47,0% | -0,3% | -0.0602 | -0.0054 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.23248 | 70 | 45,7% | 5,7% | 0.1429 | 0.1429 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0350147 AND slope_strength low80@0.271206 | 59 | 42,4% | 2,4% | 0.0593 | 0.0593 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0350147 | 68 | 39,7% | -0,3% | -0.0074 | -0.0074 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.275492 | 86 | 37,2% | -2,8% | -0.0698 | -0.0698 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@59.9765 AND pullback_from_new_high_atr low50@1.04913 | 62 | 43,5% | 9,0% | 0.3065 | 0.2697 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04913 | 78 | 41,0% | 6,5% | 0.2308 | 0.1940 |
| RR2_rsi_high60 | 1 | rsi high60@59.9765 | 87 | 40,2% | 5,7% | 0.2069 | 0.1701 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 85 | 38,8% | 4,3% | 0.1647 | 0.1279 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0350147 | 66 | 36,4% | 1,8% | 0.0909 | 0.0541 |
| RR2_volz_high50 | 1 | vol_z high50@-0.290896 | 84 | 32,1% | -2,4% | -0.0357 | -0.0725 |

