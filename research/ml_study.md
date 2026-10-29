# Which features and which model? Weekly ML study

*Script: `ml_study.py` (features in `ml_features.py`, `ml_features2.py`).
S&P 500 stocks, point-in-time membership, 287,428 stock-weeks, out-of-sample
2015-01 → 2026-10. Every test year uses models trained only on earlier weeks.
All choices (features, models, tuning grid, portfolio rules) were fixed before
the first run.*

## Setup

- **Target:** next week's return, as a percentile rank within the week.
- **35 features in 7 groups:**

| Group | Features | Source |
|---|---|---|
| Base (13) | 1/6/12-month momentum, change in momentum, 1- and 6-month volatility, max daily return, distance to 52-week high, beta, dollar volume, volume trend, market trend, market volatility | daily prices |
| New price (7) | 1-week return, overnight and intraday returns (1 month), idiosyncratic volatility, Amihud illiquidity, return skewness, abnormal volume | daily prices incl. opens |
| Industry (2) | sector momentum, return relative to sector | prices + GICS sector |
| Seasonality (1) | the stock's average return in the coming calendar month in earlier years | prices from 2002 |
| Analyst (4) | number of actions, net price-target raises, average target change, upgrades − downgrades | Yahoo Finance actions |
| Insider (3) | purchases, $ bought, CEO/CFO buying (91 days) | OpenInsider (SEC Form 4) |
| Fundamental (5) | ROA, gross profitability, asset growth, leverage, quarterly earnings growth | SEC XBRL, with filing lags |

- **Quality measure:** rank IC, the average weekly correlation between predicted
  and actual return rankings. 0.01–0.02 is typical for a useful equity signal;
  a t-stat around 2 or more is needed before it is more than noise.

## A. Which data carries information? (boosted trees, default settings)

| Features | Rank IC | t-stat | Top − bottom decile, per year |
|---|---|---|---|
| Base (13) | +0.0114 | 1.6 | +1.9% |
| **+ new price (7)** | **+0.0147** | **2.1** | +4.1% |
| + industry | +0.0104 | 1.5 | +4.2% |
| + seasonality | +0.0101 | 1.4 | +4.7% |
| + analyst | +0.0135 | 1.9 | +3.3% |
| + insider | +0.0123 | 1.7 | +3.0% |
| + fundamental & earnings | +0.0120 | 1.7 | +3.3% |
| All 35 | +0.0089 | 1.4 | +2.1% |

- Only the **new price features** pushed the model to a significant level (t = 2.1).
- **All 35 together did worse than the base set**: weak extra inputs added
  more noise than information, a classic overfitting pattern in finance.

## B. Which model? (all 35 features)

| Model | Rank IC | t-stat | 2015–20 | 2021–26 | Decile spread/yr |
|---|---|---|---|---|---|
| **Reversal (no learning)** | **+0.0201** | **2.7** | +0.018 | +0.022 | **+9.8%** |
| Ridge | +0.0092 | 1.2 | +0.001 | +0.018 | +1.8% |
| Boosted trees, default | +0.0089 | 1.4 | +0.010 | +0.008 | +2.1% |
| **Boosted trees, tuned in-window** | +0.0105 | 1.6 | +0.013 | +0.008 | +3.4% |
| Neural net (64-32, 3 seeds) | +0.0052 | 1.0 | +0.002 | +0.009 | +1.0% |
| Ensemble (ridge + tuned trees + net) | +0.0104 | 1.5 | +0.008 | +0.013 | +4.0% |

- Tuning inside each training window helped the trees a little; the neural
  net was the weakest. None of the learned models beat the one-line reversal
  rule on prediction quality.

## C. What does the model use? (permutation importance, tuned trees, 2021–26)

| Rank | Feature | IC lost when shuffled |
|---|---|---|
| 1 | last month's return (reversal) | 0.0043 |
| 2 | intraday return, last month | 0.0037 |
| 3 | 6-month volatility | 0.0022 |
| 4 | last week's return | 0.0018 |
| 5 | distance to 52-week high | 0.0013 |
| 6 | volume trend | 0.0011 |
| 7 | seasonality | 0.0009 |
| 8 | 1-month volatility | 0.0007 |
| 9 | dollar volume | 0.0006 |
| 10 | return skewness | 0.0004 |

At a one-week horizon the model relies almost entirely on **recent price and
volume behaviour**. Analyst, insider and fundamental inputs ranked near zero:
they move slowly and are mostly priced in by the time a weekly model sees them.

## D. Portfolios: 20 stocks, sell when out of the top 100, equal weight

Returns per year after costs, S&P 500 over exactly the same days. Sharpe here
is mean/std of weekly returns (no risk-free rate), so compare within the table.

| Entry | Model | USD balance | Full cost | Sharpe | Max drop | 2015–20 | 2021–26 |
|---|---|---|---|---|---|---|---|
| Monday open | S&P 500 | +13.7% | | 0.94 | −19.8% | +113% | +116% |
| Monday open | Reversal | +17.9% | +13.6% | 0.79 | −40.0% | +144% | +189% |
| Monday open | **Tuned boosted trees** | **+20.8%** | **+14.6%** | **0.90** | **−23.4%** | **+229%** | **+187%** |
| Monday open | Neural net | +14.6% | +10.0% | 0.76 | −25.2% | +112% | +138% |
| Monday open | Ensemble | +15.7% | +10.8% | 0.77 | −26.3% | +186% | +96% |
| Monday close | S&P 500 | +10.7% | | 0.78 | −17.5% | +105% | +63% |
| Monday close | Reversal | +18.1% | +13.8% | 0.85 | −36.3% | +187% | +152% |
| Monday close | **Tuned boosted trees** | +16.5% | +10.5% | 0.79 | −21.7% | +151% | +143% |

- **Best overall: tuned boosted trees bought at Monday's open.** +20.8% a year
  vs +13.7% for the index, ahead in both halves, with a worst drop close to
  the index's (−23% vs −20%) and a similar Sharpe ratio. It beats the index
  on return without the deep drops of plain reversal.
- Its weekly IC is modest, but its **top picks** are good; portfolios only use
  the top of the ranking.
- With the 0.15% FX fee on every trade the edge shrinks to about +1 point; a
  USD balance is essential.

## Conclusions

1. **Information is in short-term price behaviour**, not in slow data, at this
   horizon. A data-science answer to "what features matter": reversal,
   intraday returns, volatility and volume.
2. **More features hurt** unless the model can tell signal from noise.
3. **Tuned gradient-boosted trees** were the best learner; neural nets
   underperformed on this tabular, noisy data, as is common.
4. **Caveats:** stocks later removed from the index are missing (QuantConnect
   check pending); 6 models × 2 entry times were compared, so the best
   result needs a deflated Sharpe ratio; and Sharpe ratios here exclude the
   risk-free rate.

## Next steps that follow from these results

- **Feature selection inside the training window** (choose feature groups on
  the validation weeks, not on test results), to test whether a
  "base + new price" model is better without peeking.
- **Chart-image CNN** (Jiang, Kelly & Xiu, 2023): since the information is in
  recent price paths, let a convolutional network read the 20-day chart. This
  is where GPU compute (Aalto) would be justified.
- **QuantConnect verification** of reversal and the tuned-tree portfolio on
  survivorship-free data.

## E. Feature selection inside each training window (`ml_select.py`)

Greedy forward selection over the 6 feature groups, on the last 104 training
weeks only, then in-window tuning, then the test year. No test data used for
any choice.

**Groups chosen per year:**

| Year | Chosen groups (added to the 13 base features) |
|---|---|
| 2015 | new price, industry |
| 2016 | industry |
| 2017 | new price |
| 2018 | seasonality |
| 2019 | insider |
| 2020 | industry |
| 2021 | industry, analyst |
| 2022 | insider, industry |
| 2023 | fundamental, insider |
| 2024 | insider |
| 2025 | fundamental |
| 2026 | new price |

| Model | Rank IC | t | 2015–20 | 2021–26 | Decile spread/yr |
|---|---|---|---|---|---|
| Reversal (rule) | +0.0201 | 2.7 | +0.018 | +0.022 | +9.8% |
| Tuned trees, all 35 features | +0.0105 | 1.6 | +0.013 | +0.008 | +3.4% |
| **Tuned trees, in-window selection** | **+0.0149** | **2.0** | **+0.016** | **+0.014** | **+5.0%** |

| Portfolio (20 stocks, USD balance) | Monday open | Monday close |
|---|---|---|
| S&P 500, same days | +13.7% | +10.7% |
| Tuned trees, all features | **+20.8%** (max drop −23%) | **+16.5%** (−22%) |
| Tuned trees, selected features | +19.7% (−26%) | +14.1% (−25%) |

Findings:
- **Selection improved prediction quality** across the whole ranking (IC
  +0.0105 → +0.0149, t = 2.0, better in both halves), confirming that fewer,
  well-chosen inputs beat "use everything".
- **It did not improve the portfolio**, which only uses the top 20 of ~480
  stocks; a better overall ranking does not guarantee better top picks.
- **The chosen groups changed almost every year.** No feature set is best
  all the time; which information matters shifts with market conditions. A
  model with fixed inputs should not be expected to stay optimal.
- Simple reversal still had the strongest prediction quality.

## F. Survivorship check: reversal fails on bias-free data

QuantConnect (S&P 500 as it was on each date, including later-removed
stocks), weekly reversal, 10 stocks, buffer 100: **+6.5% a year vs +13.0% for
the S&P 500** (2015-01 → 2024-09, worst drop −65% vs −34%), against +18.7% in
our survivor-only data. Details in `quantconnect/README.md` (the run's
headline number is invalid because of a VIAC price error).

Implication for the ML results above: the weekly models lean mostly on
reversal-type features (last month's and intraday returns), so their
portfolio returns are probably inflated by the same bias. **Comparisons
between models on the same data remain meaningful; absolute returns do not**
until they are rechecked on bias-free data.

## G. Chart-image CNN (`ml_cnn.py`)

After Jiang, Kelly & Xiu (2023): each stock's last 20 days drawn as a 64×60
black-and-white chart (OHLC bars, 20-day moving average, volume); a CNN
predicts whether next week's return is positive. Laptop-sized network
(channels 16/32/64, ~100k parameters), average of 3 seeds. Trained once on
2012-06 → 2016 (70,681 images), early stopping on 2017 (18,722), tested on
2018 → 2026 (198,025). Boosted trees were also trained once on the same window
for a like-for-like comparison. Settings fixed before the run.

**Prediction quality, test 2018–2026**

| Model | Rank IC | t | 2018–21 | 2022–26 | Decile spread/yr |
|---|---|---|---|---|---|
| Reversal (rule) | +0.0229 | 2.6 | +0.023 | +0.023 | +12.2% |
| Trees, walk-forward (retrained yearly) | +0.0139 | 1.8 | +0.020 | +0.009 | +7.1% |
| Trees, trained once (same window as CNN) | +0.0265 | 3.5 | +0.031 | +0.023 | +20.2% |
| **CNN on chart images** | +0.0128 | **2.2** | +0.003 | +0.021 | +5.1% |
| **CNN + trees (average rank)** | +0.0254 | **3.8** | +0.022 | **+0.028** | +12.6% |

**Portfolios, 2018–2026** (20 stocks, sell outside top 100, equal weight;
the table columns are 2018–20 and 2021–26)

| Entry | Model | USD balance | Full cost | Max drop |
|---|---|---|---|---|
| Monday open | S&P 500 | +14.6% | | −19.8% |
| Monday open | Trees, walk-forward | +23.6% | +17.1% | −23.4% |
| Monday open | Trees, trained once | +21.5% | +15.3% | −29.0% |
| Monday open | CNN | +8.4% | −2.8% | −23.2% |
| Monday open | CNN + trees | +16.2% | +6.9% | −22.9% |

Findings:
- **The CNN learned a real but weak signal from pictures alone** (t = 2.2,
  no hand-made features), almost entirely in 2022–26.
- **It adds information the trees don't have:** averaging CNN and tree
  rankings gave the most statistically reliable prediction of the whole
  project (t = 3.8) and the best 2022–26 IC.
- **As a trading strategy on its own it fails:** its rankings change a lot
  from week to week, and the extra trading costs push it below the index
  (−2.8% a year at full cost).
- **Training was unstable on a CPU-sized setup:** validation loss jumped
  between 0.69 (coin-flip level) and 0.91 across epochs and seeds. The paper
  used a 16× wider network, lower learning rates and more runs, which is
  what GPU time (Aalto) would allow.
- Unexpected: trees trained **once** on 2012–2017 predicted better than
  trees retrained every year (IC +0.0265 vs +0.0139). More recent data did
  not help, in line with the shifting feature importance in section E.
- Same caveat as before: survivor-only data; absolute returns are inflated,
  comparisons between models on the same data are fair.
