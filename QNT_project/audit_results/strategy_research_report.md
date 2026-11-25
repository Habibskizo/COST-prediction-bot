# Are ICT/AMD suitable for QNT/USD? And are there better strategies?
Executed 2026-11-21 by `qnt_audit/strategy_research.py`. It uses **only data before 2026-09-30**; Oct–Nov 2026 was not used. The protocol was pre-registered in AUDIT_NOTES §4f.
Assumptions: long/cash only; decide at close t, enter at the next open; 0.15% cost per side. Full tables: `ict_amd_setup_diagnostics.csv` and `strategy_research_pre_test.csv`.

## 1. ICT / AMD flags (60 tests: 20 flags × horizons of 1/3/5 days)
| Finding | Evidence |
|---|---|
| Most flags have **no reliable edge** on QNT daily bars | Only 2 of 60 tests survive the Benjamini–Hochberg correction at q < 0.10 |
| **`dist_down`** (AMD bearish distribution) is the one robust signal, and it is **bearish** | Over the next 3–5 days, price fell after 69–74% of signals, against a 52–55% base rate. Edge −4.4% / −6.4% per signal, q = 0.005 / 0.0005, same sign in all three sub-periods, n = 74 |
| `bos_up` (ICT break of structure up) is weakly bullish | +2.1% over 1 day and +3.1% over 3 days; p ≈ 0.01, but q = 0.16 after correction, so not significant |
| FVG, order blocks, liquidity sweeps and MSS are indistinguishable from noise | p > 0.05, or the sign is unstable across periods |
| **The ICT/AMD composite as a long strategy fails** | −67% total; Sharpe 0.77 (2018–21), **−0.83 (2022–23)**, **−0.64 (2024–26)** |

Caveat: signals on consecutive days share forward windows, so the p-values are optimistic. `dist_down` is a hypothesis worth testing, not a proven edge.

**Verdict: ICT/AMD, as implemented, does not suit QNT as a buy-signal generator.** Its only useful part is `dist_down`, which works as a *risk-off / exit filter*.

## 2. Alternative strategies (textbook parameters, not tuned)
| Strategy | Sharpe 2019–26/09 | Max DD | Sharpe 2018–21 / 2022–23 / 2024–26 |
|---|---|---|---|
| Buy & hold | 1.05 | −89% | 1.71 / 0.27 / 0.62 |
| **Donchian 20/10 breakout** | 0.90 | **−66%** | 1.38 / 0.51 / 0.57 |
| TSMOM 90d | 0.87 | −83% | 1.46 / −0.21 / 0.60 |
| SMA50 trend | 0.80 | −84% | 1.11 / 0.77 / 0.49 |
| RSI(2) pullback above SMA200 | 0.76 | −57% | 1.20 / 0.15 / 0.45 |
| Vol-targeted SMA50 (40%) | 0.65 | **−45%** | 0.86 / 0.71 / 0.41 |
| ICT/AMD composite | 0.10 | −92% | 0.77 / −0.83 / −0.64 |

Under the pre-registered rule, a strategy needed a positive Sharpe in every period *and* a Sharpe at least equal to buy-and-hold's. **None qualified, so no strategy was added to the paper test.** Buy-and-hold's pre-test Sharpe is inflated by the 2021 bull market and the Sept 2026 spike (+370%).

Trend and breakout rules (Donchian, vol-targeted trend) cut drawdowns substantially and stayed positive in every period. They are the most credible directions for future research on QNT.

## 3. Why I did not compute Oct–Nov results for these alternatives
Choosing whichever strategy happened to make money in Oct–Nov 2026 and presenting it as a test result would be selection on the test window. It would almost certainly not repeat. Under the protocol, any of these strategies can only be evaluated on candles *after* it is chosen.

## 4. Honest ways to improve (each needs new, future-only evaluation)
1. **Change the target, not the threshold.** The 1-day SELL/HOLD/BUY label is close to noise: confirmation balanced accuracy is about 0.40, and in Oct–Nov it was 0.35. The 3-day volatility-scaled experiment (notebook cell 56) and a binary "risk-on/risk-off" target are better posed.
2. **Use `dist_down` as an exit/veto rule** in the judge (no buying, exit open positions) rather than as a feature in a noisy MLP.
3. **Use a trend/breakout core with volatility targeting** (Donchian or SMA50, sized to about 40% annual volatility). The MLP becomes an optional filter, tested by ablation.
4. **Add a BTC regime filter** (trade QNT long only when BTC > SMA50). This needs the BTC data timestamp check from audit item M3.
5. **Calibrate probabilities and abstain** (the advanced layer in cell 52). Accuracy on traded signals matters more than overall accuracy.

None of these can be proven by 30 Nov: 9 remaining days is too small a sample to show skill.
