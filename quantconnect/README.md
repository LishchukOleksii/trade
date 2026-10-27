# Running the strategy on QuantConnect

`main.py` is the momentum + Nasdaq trend strategy rewritten for QuantConnect
(LEAN). It reruns the backtest on data that includes companies that were
later removed from the S&P 500 or went bankrupt, so survivorship bias is
gone.

## Steps

1. Sign up for free at quantconnect.com and open **Algorithm Lab**.
2. **Create New Algorithm** → choose **Python**.
3. Open `main.py` in the new project, delete everything in it, and paste the
   full contents of this repo's `quantconnect/main.py`.
4. Press **Backtest** (rocket icon). The first run takes a few minutes.
5. Write down the results panel numbers: Compounding Annual Return, Drawdown,
   Sharpe Ratio, and the equity chart vs the SPY benchmark.
6. Change `MOMENTUM_WEIGHT = 1.0` at the top to `0.5`, backtest again; then
   `0.3`, backtest again.

Optional: set `START_YEAR = 2008` to include the 2008 crisis.

## What to compare

| Run | Local result (biased data) | QuantConnect result |
|---|---|---|
| Momentum only (1.0) | +20.4%/yr, max drop −41% | |
| 50/50 (0.5) | +18.8%/yr, max drop −35% | |
| 30/70 (0.3) | +17.7%/yr, max drop −32% | |
| S&P 500 | +14.7%/yr, max drop −34% | (benchmark line) |

If the QuantConnect numbers are clearly lower, the gap is roughly what the
survivorship bias was worth: report both in the thesis. Two other differences:
QuantConnect resets every position to equal weight each month, while the
local test let winners grow; and it charges per-share commissions instead of
Trading 212's FX fee.

If you get an error, copy the message from the Console tab.

## Results (run Oct 2026, data 2013-01 → 2026-07, all on the same method)

| | per year | volatility | Sharpe | max drop | 2013–18 | 2019–26 | 2022 |
|---|---|---|---|---|---|---|---|
| S&P 500 (SPY) | +14.5% | 16.8% | 0.80 | −34% | +93% | +226% | −19% |
| Momentum only, local (biased) | +19.8% | | | −41% | +112% | +515%* | +15% |
| Momentum only, QuantConnect | +16.8% | 34.2% | 0.56 | −45% | **+38%** | +485% | +13% |
| 50% momentum + 50% trend, QC | +16.8% | 22.9% | 0.71 | −34% | +75% | +367% | +2% |

\* local test ran to Oct 2026.

- Survivorship bias was worth about 3 points a year (19.8% → 16.8%).
- On clean data momentum still beat SPY over the whole period, but only
  because of 2019–2026; it badly lagged in 2013–2018 (+38% vs +93%).
- Neither version beat SPY on Sharpe ratio. The 50/50 mix matched SPY's
  worst drop with ~2 points/yr more return.
