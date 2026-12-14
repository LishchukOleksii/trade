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

---

# Weekly reversal (`reversal.py`)

Rechecks the weekly reversal result from `ml_short_costs.py` on data that
includes every stock that was in the S&P 500 at the time, including ones
later removed after crashing. That bias matters most for a strategy that buys
recent losers.

## Steps

1. Algorithm Lab → **Create New Algorithm** → **Python**.
2. Replace `main.py` with the full contents of `quantconnect/reversal.py`.
3. **Backtest**. Rename the run "reversal buffer 100".
4. Change `BUFFER = 100` to `BUFFER = 50`, backtest again ("reversal buffer 50").
5. Optional: `START_YEAR = 2008` with `BUFFER = 100` to include 2008.
6. Download each result as JSON (as before) and send it.

## What to compare

| Run | Local (biased data, USD-balance costs, 2015–2026) | QuantConnect |
|---|---|---|
| Reversal, buffer 100 | +18.7%/yr; 2015–20 +229%, 2021–26 +133% | |
| Reversal, buffer 50 | +17.4%/yr; 2015–20 +205%, 2021–26 +120% | |
| S&P 500, Monday-to-Friday days only | +10.7%/yr | (QuantConnect's SPY line is the full-week index, about +13.5%/yr) |

Differences to expect besides the bias: QuantConnect resets all 10 positions
to equal weight each week (a little more trading), charges US per-share
commissions, and holds positions over weekends. Its SPY line therefore covers
the whole week, unlike the local Monday-to-Friday comparison. If the result
falls close to SPY or below, the local edge was mostly survivorship bias.

## Reversal results (run "Fat Yellow Green Dolphin", buffer 100, 2015-01 → 2026-07)

QuantConnect's headline (+33.3%/yr, net profit +2,707%) is **not valid**: a
price error in VIAC (ViacomCBS/Paramount, renamed and merged) made the
portfolio jump +705% on 2024-09-20 and +71% on 2025-07-09 while it held VIAC.

| | per year | volatility | worst drop |
|---|---|---|---|
| Reversal, 2015-01 → 2024-09-19 (before the glitch) | **+6.5%** | 33.5% | −64.6% |
| S&P 500, same dates | +13.0% | 17.8% | −33.7% |
| Reversal, whole period, glitch days set to 0 | +5.5% | 33.3% | −64.6% |
| S&P 500, same dates | +13.7% | 17.6% | −33.7% |
| Reversal, local study (survivor-only data) | +18.7% | | −42% |

**Conclusion:** on survivorship-free data, weekly reversal trails the index by
~7–8 points a year with twice the risk. Survivorship bias was worth ~12 points
a year for this strategy (vs ~3 for momentum): buying recent losers often
means buying companies that keep falling and are later removed from the index,
which survivor-only data never contains.

---

# Momentum 50/50 mix (`momentum_mix.py`)

Rechecks the best momentum result (fixed 50/50 of plain and residual +
quality momentum, `momentum_regime.py`) on survivorship-free data.

## Steps

1. Algorithm Lab → **Create New Algorithm** → **Python**.
2. Replace `main.py` with `quantconnect/momentum_mix.py`.
3. **Backtest** with `PLAIN_WEIGHT = 0.5`; rename the run "mix 50/50".
4. Run again with `PLAIN_WEIGHT = 0.0` ("resid+quality") and with
   `PLAIN_WEIGHT = 1.0` ("plain"), so all three use the same data and engine.
5. Download each result as JSON and send it.

The first run may take longer: the algorithm reads fundamentals for all US
stocks every day to keep the quality scores current.

## What to compare (2013 → latest)

| Run | Local (survivor-only) | QuantConnect |
|---|---|---|
| Plain momentum | +17.5%/yr, Sharpe 0.63, max drop −41% | (earlier run: +16.8%/yr, −45%) |
| Residual + quality | +14.8%/yr, Sharpe 0.71, −33% | |
| 50/50 mix | +16.6%/yr, Sharpe 0.70, −36% | |
| S&P 500 | +14.7%/yr | (benchmark line, about +14.5%/yr) |

What matters most: does the mix still beat the S&P 500 in both 2013–18 and
2019–26, and does residual + quality still cut the worst drop?

## Momentum mix results (runs Dec 2026, data 2013-01-01 → 2026-09-16)

Run directly through QuantConnect (project 41010268: "mix 50/50",
"resid+quality only", "plain only"). No data glitches: the only daily moves
above 8% are real market days (March 2020, 2025-04-09, June–July 2026).

| | per year | max drop | Sharpe (QC) | 2013–18 | 2019–26 | 2022 | local (survivor-only) |
|---|---|---|---|---|---|---|---|
| S&P 500 | +14.8% | −34% | | +98% | +237% | −18% | +14.7% |
| Plain momentum | **+15.9%** | −45% | 0.48 | +40% | **+437%** | +14% | +17.5% |
| 50/50 mix | +13.5% | −36% | 0.46 | +55% | +265% | +1% | +16.6% |
| Residual + quality | +10.1% | **−29%** | 0.38 | +67% | +123% | −12% | +14.8% |

- **Only plain momentum beat the index on clean data**, and only thanks to
  2019–26; it trailed badly in 2013–18 (+40% vs +98%).
- **The improvements did not survive.** Residual + quality lost 4.7 points a
  year against its local result, the mix 3.1, plain momentum 1.6. The
  defensive version still had the smallest worst drop (−29%) and the mix was
  the only one positive in 2022 besides plain, but neither beat the index.
- Survivorship bias flattered the steadier, quality-tilted version the most:
  survivor-only data rewards exactly the "solid" companies that stayed in.
