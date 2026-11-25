# QNT/USD frozen-model paper test, 2026-10-01 to 2026-11-30

**Status:** IN PROGRESS. Data to 2026-11-20 (sha256 b61cc034a482b48f…). Portfolio valued at the close of 2026-11-20.

**This is a hypothetical paper simulation, not live trading and not evidence of profitability.**

## Protocol (pre-registered, AUDIT_NOTES §4c)
- Model: MLP (`build_model`), 47 features, lookback 3, config {'dropout': 0.3, 'l2': 0.01, 'lr': 0.0003} chosen on 2022–2023 validation only.
- Trained once on labels with outcome ≤ 2026-09-29 (strictly before 2026-09-30). No retraining during the test.
- theta = 0.0333 (0.5×σ of training next-day returns); ATR_EXTREME = 0.1935 (training rows only).
- USD 1,000,000; fee 0.10% + slippage 0.05% per side; decision at close t, fill at open t+1; ATR stop; 2% risk sizing; long/cash only.
- Decisions 2026-09-30 → 2026-11-20: dates before 2026-11-19 were **already viewed** in earlier notebook runs; dates from 2026-11-19 are the **sealed forward test**.

## Portfolio (headline = FULL)
|             | start      | end        |   final_usd |   return_% |   max_dd_% |   sharpe_ann365 |   executions |   closed_trades |   fees_usd |   slippage_usd |   turnover_usd |   liquidation_value |
|:------------|:-----------|:-----------|------------:|-----------:|-----------:|----------------:|-------------:|----------------:|-----------:|---------------:|---------------:|--------------------:|
| FULL        | 2026-09-30 | 2026-11-20 |   944758.80 |      -5.52 |      -5.52 |           -2.54 |         9.00 |            2.00 |    1006.19 |         503.02 |     1006851.29 |           944377.27 |
| NN          | 2026-09-30 | 2026-11-20 |   966387.17 |      -3.36 |      -4.74 |           -1.60 |        20.00 |            5.00 |    2574.68 |        1287.28 |     2576087.42 |           966077.23 |
| AMD         | 2026-09-30 | 2026-11-20 |  1000000.00 |       0.00 |       0.00 |          nan    |         0.00 |            0.00 |       0.00 |           0.00 |           0.00 |          1000000.00 |
| Buy&Hold    | 2026-09-30 | 2026-11-20 |   486033.05 |     -51.40 |     -51.40 |           -5.05 |       nan    |          nan    |     nan    |         nan    |         nan    |              nan    |
| Always HOLD | 2026-09-30 | 2026-11-20 |  1000000.00 |       0.00 |       0.00 |          nan    |       nan    |          nan    |     nan    |         nan    |         nan    |              nan    |

FULL final value: **USD 944,758.80** (-5.52%), liquidation value USD 944,377.27. Buy & hold: USD 486,033.05 (-51.40%).
Sharpe is annualised with √365 over a short window and is not meaningful at this sample size.

**Shuffled-probability benchmark** (200 permutations, FULL rules): median -1.69%, 5–95% [-4.73%, +1.14%]; real beats 2%.

**Cost sensitivity (FULL return %):** fee 0.05%/slip 0.05%: -5.48%, fee 0.10%/slip 0.05%: -5.52%, fee 0.30%/slip 0.10%: -5.75%, fee 0.50%/slip 0.20%: -6.02%

## Classification (1-day SELL/HOLD/BUY target)
All labelled test decisions:
```
{
 "n": 51,
 "from": "2026-09-30",
 "to": "2026-11-19",
 "class_share_SELL/HOLD/BUY": [
  0.294,
  0.51,
  0.196
 ],
 "majority_acc": 0.5098039215686274,
 "accuracy": 0.35294117647058826,
 "balanced_acc": 0.3376068376068376,
 "macro_f1": 0.3325,
 "SELL_precision": 0.4117647058823529,
 "HOLD_precision": 0.47368421052631576,
 "BUY_precision": 0.13333333333333333,
 "SELL_recall": 0.4666666666666667,
 "HOLD_recall": 0.34615384615384615,
 "BUY_recall": 0.2,
 "log_loss": 1.1916396617889404,
 "log_loss_in_window_prior(optimistic ref)": 1.0228626143903623,
 "n_signals": 32,
 "directional_acc": 0.5,
 "dir_acc_95ci": [
  0.319,
  0.681
 ],
 "confusion(rows=true S/H/B)": [
  [
   7,
   4,
   4
  ],
  [
   8,
   9,
   9
  ],
  [
   2,
   6,
   2
  ]
 ]
}
```
Previously viewed part only:
```
{
 "n": 50,
 "from": "2026-09-30",
 "to": "2026-11-18",
 "class_share_SELL/HOLD/BUY": [
  0.28,
  0.52,
  0.2
 ],
 "majority_acc": 0.52,
 "accuracy": 0.36,
 "balanced_acc": 0.34871794871794876,
 "macro_f1": 0.33942652329749107,
 "SELL_precision": 0.4117647058823529,
 "HOLD_precision": 0.47368421052631576,
 "BUY_precision": 0.14285714285714285,
 "SELL_recall": 0.5,
 "HOLD_recall": 0.34615384615384615,
 "BUY_recall": 0.2,
 "log_loss": 1.1906235218048096,
 "log_loss_in_window_prior(optimistic ref)": 1.0183597347658937,
 "n_signals": 31,
 "directional_acc": 0.5161290322580645,
 "dir_acc_95ci": [
  0.331,
  0.698
 ],
 "confusion(rows=true S/H/B)": [
  [
   7,
   4,
   3
  ],
  [
   8,
   9,
   9
  ],
  [
   2,
   6,
   2
  ]
 ]
}
```
Sealed forward part:
```
{
 "n": 1,
 "from": "2026-11-19",
 "to": "2026-11-19",
 "class_share_SELL/HOLD/BUY": [
  1.0,
  0.0,
  0.0
 ],
 "majority_acc": 1.0,
 "accuracy": 0.0,
 "balanced_acc": 0.0,
 "macro_f1": 0.0,
 "SELL_precision": 0.0,
 "HOLD_precision": 0.0,
 "BUY_precision": 0.0,
 "SELL_recall": 0.0,
 "HOLD_recall": 0.0,
 "BUY_recall": 0.0,
 "log_loss": 1.2424514293670654,
 "log_loss_in_window_prior(optimistic ref)": 2.2204460492503136e-16,
 "n_signals": 1,
 "directional_acc": 0.0,
 "dir_acc_95ci": [
  0.0,
  0.975
 ],
 "confusion(rows=true S/H/B)": [
  [
   0,
   0,
   1
  ],
  [
   0,
   0,
   0
  ],
  [
   0,
   0,
   0
  ]
 ]
}
```

## Ledger
`paper_ledger_frozen_20260930.json`: 51 blocks, 0 added this run, chain valid. Pending decision without a fill yet: 2026-11-20.
