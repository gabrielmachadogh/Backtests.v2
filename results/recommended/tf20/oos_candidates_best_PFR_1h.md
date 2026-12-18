# OOS CANDIDATES BEST (PFR 1h)

Regras FIXAS (pré-definidas). Thresholds calculados no TREINO.

## RR 1.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1_magap_high60 | 1 | ma_gap_pct high60@1.22051 | 49 | 46,9% | 1,6% | -0.0612 | 0.0316 |
| RR1_ret3_high50 | 1 | ret_3_pct high50@0.0350671 | 44 | 45,5% | 0,1% | -0.0909 | 0.0019 |
| RR1_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0350671 AND slope_strength low80@0.265423 | 40 | 45,0% | -0,4% | -0.1000 | -0.0072 |
| RR1_volz_high50 | 1 | vol_z high50@-0.231721 | 56 | 41,1% | -4,3% | -0.1786 | -0.0858 |

## RR 1.5

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR1p5_magap_high60 | 1 | ma_gap_pct high60@1.17501 | 48 | 45,8% | 2,8% | 0.1458 | 0.0706 |
| RR1p5_ret3_high50__AND__slope_low80 | 2 | ret_3_pct high50@0.0372722 AND slope_strength low80@0.264887 | 37 | 43,2% | 0,2% | 0.0811 | 0.0058 |
| RR1p5_ret3_high50 | 1 | ret_3_pct high50@0.0372722 | 41 | 41,5% | -1,5% | 0.0366 | -0.0387 |
| RR1p5_volz_high50 | 1 | vol_z high50@-0.237565 | 54 | 37,0% | -6,0% | -0.0741 | -0.1493 |

## RR 2.0

| name | filters | rule | trades_test | wr_test | Δwr_test | evR_test | ΔevR_test |
|---|---:|---|---:|---:|---:|---:|---:|
| RR2_rsi_high60__AND__pullback_atr_low50 | 2 | rsi high60@59.9618 AND pullback_from_new_high_atr low50@1.04024 | 45 | 44,4% | 7,8% | 0.3333 | 0.2333 |
| RR2_pullback_atr_low50 | 1 | pullback_from_new_high_atr low50@1.04024 | 52 | 44,2% | 7,6% | 0.3269 | 0.2269 |
| RR2_rsi_high60 | 1 | rsi high60@59.9618 | 60 | 41,7% | 5,0% | 0.2500 | 0.1500 |
| RR2_after_new_high_recent_flag_high50 | 1 | after_new_high_recent_flag high50@1 | 53 | 41,5% | 4,8% | 0.2453 | 0.1453 |
| RR2_ret3_high50 | 1 | ret_3_pct high50@0.0372324 | 40 | 37,5% | 0,8% | 0.1250 | 0.0250 |
| RR2_volz_high50 | 1 | vol_z high50@-0.257315 | 54 | 33,3% | -3,3% | -0.0000 | -0.1000 |

