# How the biggest quant firms build trading models

*Research notes for the thesis, October 2026. The leading firms keep their
models secret, so this summarises what is publicly documented: papers written
by the firms' own researchers, academic research the industry builds on, and
reliable reporting. Where something is inferred rather than documented, the
text says so.*

---

## 1. The landscape: four kinds of quant firm

| Type | Examples | What they trade | Holding period | Edge comes from |
|---|---|---|---|---|
| **Market makers / HFT** | Citadel Securities, Jane Street, Virtu, Hudson River Trading, Jump | Quote both sides of stocks, ETFs, options, bonds | Seconds to minutes | Speed, technology, order-flow and inventory models |
| **Statistical arbitrage** | Renaissance (Medallion), D.E. Shaw, Two Sigma, WorldQuant, Citadel GQS | Thousands of stocks, long and short, market-neutral | Hours to days | Combining very many small, short-lived signals |
| **Factor / "smart beta"** | AQR, Dimensional, BlackRock Systematic | Diversified portfolios tilted to value, momentum, quality, low risk | Months | Long-documented risk premia, low cost, diversification |
| **Systematic macro / trend (CTAs)** | Man AHL, Winton, AQR managed futures, Bridgewater (systematic macro) | Futures on indices, bonds, currencies, commodities | Weeks to months | Trend following and carry across many markets, risk control |

Our three bots sit in the last two rows: the momentum bot is a long-only
version of a **factor** strategy, the trend bot is a one-market version of a
**CTA** trend follower, and the insider bot is an **alternative-data signal**,
the kind of input stat-arb firms feed into their models.

---

## 2. What each type actually does

### 2.1 Renaissance Technologies: pattern-finding at scale

- The Medallion fund is the most successful track record known: about **66% a
  year before fees (≈39% after) from 1988 to 2018** (Zuckerman, *The Man Who
  Solved the Market*, 2019). It lost money in only three months during the
  2000s, a decade that included the 2007 "quant quake" and 2008
  ([Bloomberg](https://www.bloombergquint.com/amp/businessweek/the-unsolved-mystery-of-the-medallion-fund-s-success)).
- **Documented:** short-horizon statistical arbitrage in equities, alongside
  futures models; key researchers (Mercer, Brown) came from IBM's
  speech-recognition group, which used **hidden Markov models and the
  Baum–Welch algorithm** to find structure in noisy sequences
  ([Quartr](https://quartr.com/insights/edge/renaissance-technologies-and-the-medallion-fund)).
- **Implementation (from Zuckerman's reporting):** one shared model for the
  whole firm rather than competing teams; enormous cleaned historical
  datasets; thousands of weak signals that are each right only slightly more
  than half the time; very many small trades; strict cost modelling.
- **The specific models are not public.** Treat any "Renaissance strategy" code
  online as imitation.

### 2.2 WorldQuant and stat-arb firms: the "alpha factory"

The clearest public window into how stat-arb firms work is
**"101 Formulaic Alphas"** (Kakushadze, Lauprete & Tulchinsky, 2016,
[arXiv:1601.00991](https://arxiv.org/abs/1601.00991)), written by WorldQuant
researchers, which published 101 real signals as formulas:

- Mostly **price and volume** formulas, a few with fundamentals, often
  **industry-neutralised** (compare a stock only to its industry peers).
- Average holding period **0.6–6.4 days**; average correlation between alphas
  only **≈16%**.
- Individual alphas are weak. The firm **combines thousands into one
  "mega-alpha"** and trades that, so buy and sell signals cancel internally and
  trading costs fall
  ([summary](https://hedgefundalpha.com/strategies/101-formulaic-alphas/)).

Typical pipeline at such firms (industry-standard, described in many
practitioner texts; e.g. López de Prado, *Advances in Financial Machine
Learning*, 2018):

1. **Data:** point-in-time, survivorship-free prices and fundamentals (CRSP,
   Compustat, analyst databases), plus alternative data.
2. **Signal research:** thousands of candidate alphas, each tested out of
   sample.
3. **Combination:** weighting signals by their predictive power and correlation
   (regressions, shrinkage, and increasingly machine learning).
4. **Risk model:** a factor model (Barra/Axioma-style) that splits each stock's
   risk into market, sector, style and stock-specific parts.
5. **Optimiser:** chooses positions to maximise expected return minus risk minus
   **trading costs**, under constraints: market-neutral, sector-neutral,
   position limits, turnover limits.
6. **Execution:** algorithms that slice orders to limit market impact
   (Almgren & Chriss, 2000).
7. **Monitoring:** live P&L against backtest; signals that decay get retired.

### 2.3 AQR and factor investors: a few strong, well-documented premia

- AQR's core is **four styles: value, momentum, carry, defensive/quality**,
  applied in every asset class and **combined because they diversify each other**
  (Asness, Moskowitz & Pedersen, "Value and Momentum Everywhere", *Journal of
  Finance*, 2013).
- Value and momentum are **negatively correlated**: when one has a bad year the
  other often does well, so the combination is much smoother than either alone.
- Implementation: broad diversified portfolios (hundreds of stocks, not 10),
  monthly rebalancing, cost-aware trading, risk targeting.
- Published research is a strength. Much of what AQR does is in the open
  literature, which makes it the best model for a thesis.

### 2.4 Man AHL, Winton and CTAs: trend following

- **Time-series momentum** (Moskowitz, Ooi & Pedersen, *Journal of Financial
  Economics*, 2012): in each of ~60 futures markets, go long if its past
  12-month return is positive, short if negative. It worked across a century of
  data and in every asset class.
- This differs from our momentum bot: trend following compares **an asset with
  its own past**; cross-sectional momentum compares **stocks with each
  other** ([etf.com](https://www.etf.com/node/93905.md)).
- **Implementation keys:**
  - **Many markets** (equities, bonds, currencies, commodities), so trends in
    some offset whipsaws in others.
  - **Volatility scaling:** each position is sized so it contributes the same
    risk; a quiet bond future gets a large position, a wild commodity a small one.
  - **Several lookback horizons** blended (e.g. 1, 3, 12 months), and trend
    strength rather than on/off signals
    ([AQR managed futures description](https://www.rcmalternatives.com/?p=4680)).
- Trend followers famously made money in 2008 and 2022, when stocks and bonds
  fell together.

### 2.5 Market makers / HFT: speed and inventory

- Firms like Citadel Securities and Virtu quote prices on both sides and earn
  the spread, managing the risk of holding inventory (classic model: Avellaneda
  & Stoikov, 2008).
- **Implementation:** co-located servers in exchange data centres, custom
  hardware (FPGAs), microsecond latency. Jane Street builds most of its systems
  in OCaml ([comparison](https://www.quantt.co.uk/resources/citadel-jane-street-two-sigma-comparison)).
- **Not reachable for us:** it needs exchange access, capital and
  infrastructure that a retail API (one order at a time, seconds of latency)
  cannot provide.

### 2.6 Machine learning and AI

- Large firms (Two Sigma especially) are built around ML and distributed
  computing on large datasets
  ([QuantVPS overview](https://www.quantvps.com/blog/top-quant-trading-firms)).
- The best academic evidence: Gu, Kelly & Xiu, "Empirical Asset Pricing via
  Machine Learning" (*Review of Financial Studies*, 2020). Tree models and
  neural networks beat linear models at predicting stock returns, mainly by
  capturing **interactions** between signals such as momentum, liquidity and
  volatility.
- Typical uses: combining signals, reading text (news, earnings calls,
  filings, now with language models), alternative data (card transactions,
  satellite images, web traffic), and execution.
- **Caveat:** ML overfits easily on noisy financial data. Industry practice
  leans on strict out-of-sample tests, and with more firms using similar
  techniques, signals decay faster.

---

## 3. What separates professionals from typical retail bots

| | Professional practice | Typical retail bot | Our project |
|---|---|---|---|
| Data | Point-in-time, survivorship-free, cleaned | Today's tickers, free data | Fixed via QuantConnect for momentum ✅ |
| Signals | Hundreds–thousands, combined | One rule | 3 separate strategies |
| Diversification | Hundreds of positions, many asset classes | A few stocks | 10 stocks, mostly semiconductors ⚠️ |
| Risk model | Factor model; sector and style limits | None | None ⚠️ |
| Position sizing | Volatility targeting | Equal euros | Equal euros ⚠️ |
| Costs | Modelled and optimised | Ignored | Modelled in backtests ✅ |
| Overfitting control | Out-of-sample, deflated Sharpe, many trials accounted for | One pretty backtest | Train/test split, luck test ✅ |
| Shorting / market-neutral | Standard | Rare | Not possible: Trading 212 Invest API is long-only |

Overfitting deserves its own mention: Harvey, Liu & Zhu (*Review of Financial
Studies*, 2016) showed that so many factors have been tried that a new one
needs a much higher bar (t-stat ≈ 3, not 2). Bailey & López de Prado's
**deflated Sharpe ratio** (2014) corrects a backtest's Sharpe ratio for how many
variants were tried. Our project tried roughly a dozen variants, which the
thesis should state.

---

## 4. What we can realistically borrow

Ranked by usefulness for this project, given the constraints: €-sized
accounts, Trading 212 (long-only, market orders, per-order API calls), free
or QuantConnect data.

1. **Volatility-scaled momentum.** Momentum's big losses ("momentum crashes",
   Daniel & Moskowitz, 2016) come in high-volatility periods. Barroso &
   Santa-Clara ("Momentum has its moments", *Journal of Financial Economics*,
   2015) scaled the position by recent volatility, i.e. holding less when the
   strategy is volatile, and roughly **doubled momentum's Sharpe ratio** in
   historical data. Directly testable in our momentum bot.
2. **Sector limits.** 8 of our 10 momentum stocks are chip and storage
   companies, a risk any professional risk model would cap (e.g. max 3 per
   sector). Easy to add and test.
3. **A multi-asset trend follower** instead of the single Nasdaq trend bot:
   trend + volatility scaling across EU-listed ETFs for stocks, bonds, gold and
   commodities, a small-scale version of what Man AHL and AQR run.
4. **Combining styles:** momentum plus a quality or value signal (as AQR
   does). Needs fundamentals data, which QuantConnect provides for free.
5. **Deflated Sharpe ratio** in the thesis: report how many variants were
   tested and correct the Sharpe ratio accordingly.

Not feasible here: HFT and market making (infrastructure), market-neutral stat
arb (requires shorting, and short-horizon trading would be eaten by the 0.15%
FX fee on every US trade), paid alternative data.

---

## 5. References

- Almgren, R. & Chriss, N. (2000). Optimal execution of portfolio transactions. *Journal of Risk*.
- Asness, C., Moskowitz, T. & Pedersen, L. (2013). Value and momentum everywhere. *Journal of Finance*.
- Avellaneda, M. & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*.
- Bailey, D. & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*.
- Barroso, P. & Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics*.
- Daniel, K. & Moskowitz, T. (2016). Momentum crashes. *Journal of Financial Economics*.
- Faber, M. (2007). A quantitative approach to tactical asset allocation. *Journal of Wealth Management*.
- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*.
- Harvey, C., Liu, Y. & Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*.
- Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*.
- Kakushadze, Z., Lauprete, G. & Tulchinsky, I. (2016). 101 formulaic alphas. [arXiv:1601.00991](https://arxiv.org/abs/1601.00991).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Moskowitz, T., Ooi, Y. H. & Pedersen, L. (2012). Time series momentum. *Journal of Financial Economics*.
- Zuckerman, G. (2019). *The Man Who Solved the Market*. Portfolio/Penguin.

Web sources used: [Bloomberg on Medallion](https://www.bloombergquint.com/amp/businessweek/the-unsolved-mystery-of-the-medallion-fund-s-success),
[Quartr on Renaissance](https://quartr.com/insights/edge/renaissance-technologies-and-the-medallion-fund),
[Hedge Fund Alpha on 101 alphas](https://hedgefundalpha.com/strategies/101-formulaic-alphas/),
[etf.com on trend following](https://www.etf.com/node/93905.md),
[RCM on AQR managed futures](https://www.rcmalternatives.com/?p=4680),
[Quantt firm comparison](https://www.quantt.co.uk/resources/citadel-jane-street-two-sigma-comparison),
[QuantVPS firm overview](https://www.quantvps.com/blog/top-quant-trading-firms).

---

## 6. Tested on our data: do these risk controls help our momentum bot?

`momentum_risk.py`, point-in-time S&P 500 members, 2013-01 → 2026-10, after
costs, monthly rebalancing. Settings fixed before the first run (sector cap 3,
volatility target 15%, 6-month lookback, no leverage); other settings shown
afterwards as a robustness check, not tuning.

| Variant | per year | vol | Sharpe | max drop | 2013–18 | 2019–26 |
|---|---|---|---|---|---|---|
| S&P 500 | +14.7% | 16.7% | 0.82 | −34% | +93% | +245% |
| **Top-10 momentum (baseline)** | **+17.5%** | 30.6% | **0.63** | −41% | +73% | +440% |
| + sector cap 3 | +15.3% | 27.9% | 0.60 | −42% | +95% | +268% |
| + sector cap 2 / 4 | +15.1% / +16.8% | 26.5% / 28.7% | 0.61 / 0.63 | −41% / −40% | +107% / +90% | +239% / +353% |
| + vol scaling 15% | +8.8% | 17.2% | 0.49 | −34% | +44% | +124% |
| + vol scaling 20% / 25% | +11.6% / +13.9% | 21.9% / 24.5% | 0.54 / 0.59 | −41% / −41% | +61% / +72% | +184% / +250% |
| + both (cap 3, vol 15%) | +8.2% | 17.5% | 0.45 | −39% | +58% | +88% |
| Static 63% momentum + 37% cash | +12.5% | 19.2% | 0.63 | −27% | +47% | +246% |

Findings:
- **Volatility scaling hurt at every target.** It even lost to simply holding
  a constant 63% in momentum (its average exposure) and the rest in cash. So
  the *timing* itself did harm: it cut exposure after volatile periods, and in
  this sample those were usually followed by rebounds (e.g. the 2020 recovery).
  Barroso & Santa-Clara's result was for the long-short momentum factor, whose
  crashes come mainly from the short side (beaten-down losers rebounding). A
  long-only portfolio has no short side, so the mechanism largely does not apply.
- **The sector cap traded return for consistency.** Sharpe was unchanged
  (0.60–0.63). It helped in 2013–18 (cap 2: +107% vs +73%) but cost a lot in
  2019–26, when the gains came from one sector (semiconductors).
- **Conclusion:** neither control improved the strategy, so the live bot keeps
  the plain top-10 rules. A professional tool is only useful if the problem it
  solves exists in your version of the strategy.

---

## 7. Machine learning on our data (2015–2026, walk-forward, after costs)

Scripts: `ml_model.py`, `ml_features.py`, `ml_compare.py`, `ml_short.py`,
`ml_short_costs.py`. S&P 500 members point-in-time; each year's model is
trained only on earlier data. Settings fixed before running.

**Monthly horizon (24 features: price/volume, analyst, insider, SEC fundamentals).**
No model or feature set showed significant skill (best rank IC +0.014,
t = 0.9, boosted trees with fundamentals), and none beat plain 12-month
momentum (top 10: +16.6%/yr vs S&P 500 +14.0%).

**Weekly horizon.** Short-term signals were stronger: one-month reversal had
rank IC +0.020 (t = 2.7), the only significant signal in the project. With
the model's own weekly turnover (50–70% of holdings), ~0.5% round-trip costs
erased it. Two cost controls (a USD balance avoids the 0.15% FX fee; a buffer
sells a stock only when it leaves the top K) recovered much of it:

| Weekly, entry at the next day's close | sell if not in top | gross | full cost | USD balance | 2015–20 | 2021–26 |
|---|---|---|---|---|---|---|
| S&P 500, same days | | +10.7% | | | +105% | +63% |
| Boosted trees | 50 | +16.9% | +5.3% | +12.1% | +77% | +119% |
| Reversal (no learning) | 100 | +21.7% | +14.4% | +18.7% | +229% | +133% |
| Momentum (no learning) | 100 | +15.0% | +14.2% | +14.7% | +105% | +148% |

- Assuming entry at the same Friday close the signal is computed from
  overstated the ML model by ~7 points a year (+19.3% → +12.1%); a one-day
  delay is the realistic case.
- Reversal beat the index in both halves even at full cost, but with a much
  deeper worst drop (−42% vs −18% for the index on the same days).
- **Caveat that matters most here:** stocks that crashed and were later
  removed from the S&P 500 are missing from our data. A strategy that buys
  recent losers is exactly the one this flatters most. Must be rechecked on
  QuantConnect's survivorship-free data before it is believed.

### 7.1 Robustness: weights, portfolio size, entry time (`ml_robust.py`)

Settings fixed before running. Weekly, sell when a stock leaves the top 100,
2015–2026, USD-balance costs (0.10% per trade); the S&P 500 over the same days.

| Entry | Strategy | 10 stocks | 20 stocks | 30 stocks | S&P 500 |
|---|---|---|---|---|---|
| Monday open | Reversal, equal weight | +19.0% (Sharpe 0.68, DD −49%) | +17.9% (0.71, −40%) | +17.8% (0.74, −37%) | +13.7% (0.81, −20%) |
| Monday close | Reversal, equal weight | +18.7% (0.72, −42%) | +18.1% (0.76, −36%) | +17.4% (0.77, −33%) | +10.7% (0.65, −18%) |
| Monday open | Boosted trees, equal weight | +17.8% (0.69, −23%) | +16.3% (0.67, −23%) | +15.2% (0.66, −25%) | +13.7% |
| Monday close | Boosted trees, equal weight | +12.4% (0.53, −26%) | +11.5% (0.52, −25%) | +10.8% (0.51, −23%) | +10.7% |

- **Weighting:** inverse-volatility weights cut the worst drop by 2–4 points
  but lowered returns by 1–2 points and never raised the Sharpe ratio;
  score weighting added nothing consistent. Equal weights were best or tied
  in every case (consistent with DeMiguel, Garlappi & Uppal, 2009).
- **Reversal was robust:** it beat the index over the same days in all 18
  equal/inverse-vol/score × size × entry combinations, in both 2015–20 and
  2021–26. More stocks meant a smaller worst drop and a higher Sharpe; at
  Monday-close entry, 20–30 stocks beat the index's Sharpe (0.76–0.77 vs 0.65).
- **The boosted-tree model needs fast entry:** clearly ahead of the index
  when buying at Monday's open (+15–18% vs +13.7%), but level with it when
  buying at the close. Its short-term signal fades within a day.
- **Costs decide it:** with the 0.15% FX fee on every trade, reversal is only
  about level with the index at open entry. A USD balance is essential.
- Still unverified: survivorship bias (QuantConnect run pending) and the
  number of variants tried, which a deflated Sharpe ratio must account for.

---

## 8. Momentum improvements from the literature (`momentum_plus.py`)

Top 10, monthly, equal weight, after costs, S&P 500 point-in-time members,
2013-01 → 2026-10 (survivor-only data). Settings fixed before running.

| Variant | per year | vol | Sharpe | max drop | 2013–18 | 2019–26 | 2022 |
|---|---|---|---|---|---|---|---|
| S&P 500 | +14.7% | 16.7% | 0.82 | −34% | +93% | +245% | −19% |
| Plain momentum | +17.5% | 30.6% | 0.63 | −41% | +73% | +440% | +10% |
| Residual momentum (Blitz et al. 2011) | +15.8% | 23.1% | 0.69 | −39% | +81% | +324% | +1% |
| Residual + quality (gross profitability) | +14.8% | 20.5% | 0.71 | −33% | +118% | +212% | −12% |
| Momentum + quality | +15.1% | 24.2% | 0.64 | −35% | +123% | +214% | −9% |
| 52-week high (George & Hwang 2004) | +4.4% | 16.2% | 0.26 | −25% | +28% | +44% | −7% |
| Smooth momentum (Da et al. 2014) | +8.1% | 24.0% | 0.39 | −40% | +54% | +93% | −6% |

- **Residual momentum and adding quality made momentum steadier, not
  stronger:** volatility fell from 31% to 21–24%, the worst drop shrank to
  −33% (same as the index), the Sharpe ratio rose (0.63 → 0.71), and the
  weak 2013–18 period became a clear win over the index (+118% vs +93%).
  The price: much less of the 2019–26 chip boom, so lower total return.
- **52-week-high and smooth momentum failed** in large US stocks over this period.
- No variant beat the index's Sharpe ratio on this data; plain momentum keeps
  the highest return.

---

## 9. Adapting to market risk: regime switching (`momentum_regime.py`)

Switch between aggressive (plain momentum) and defensive (residual + quality)
momentum, or change the number of stocks, depending on market risk measured
at each month end. Rules fixed before running; same engine and data as §8.

| Variant | per year | Sharpe | max drop | 2013–18 | 2019–26 | 2022 |
|---|---|---|---|---|---|---|
| S&P 500 | +14.7% | 0.82 | −34% | +93% | +245% | −19% |
| Plain momentum | +17.5% | 0.63 | −41% | +73% | +440% | +10% |
| Residual + quality | +14.8% | 0.71 | −33% | +118% | +212% | −12% |
| **Fixed 50/50 of both** | **+16.6%** | **0.70** | −36% | **+96%** | **+330%** | **−1%** |
| Switch on volatility (above 3-year median → defensive) | +12.2% | 0.52 | −34% | +80% | +174% | −5% |
| Switch on trend (below 200-day avg → defensive) | +15.0% | 0.58 | −37% | +81% | +282% | +1% |
| 10 stocks when calm, 30 when volatile | +12.8% | 0.53 | −39% | +68% | +217% | +4% |

- **Every switching rule did worse than the fixed mix,** and worse than both
  static versions on the Sharpe ratio. Risk regimes are recognised late:
  volatility is highest right after a fall, which is when aggressive momentum
  recovers fastest. Switching then moves the portfolio at the wrong time
  and adds trading costs.
- **The fixed 50/50 mix is the most balanced version so far:** it beat the
  index's return in both halves (the only momentum version that did), lost
  only 1% in 2022, and kept most of plain momentum's return with lower
  risk. Diversifying across two approaches worked; timing between them did not.
- Same caveat: survivor-only data. The fixed mix is the candidate to verify
  on QuantConnect.

---

## 10. Bias-free check of the momentum improvements (QuantConnect)

S&P 500 as it was on each date, 2013-01 → 2026-09, monthly top 10 per sleeve.

| | per year | max drop | 2013–18 | 2019–26 | 2022 |
|---|---|---|---|---|---|
| S&P 500 | +14.8% | −34% | +98% | +237% | −18% |
| Plain momentum | +15.9% | −45% | +40% | +437% | +14% |
| 50/50 mix | +13.5% | −36% | +55% | +265% | +1% |
| Residual + quality | +10.1% | −29% | +67% | +123% | −12% |

On clean data the residual + quality improvement and the 50/50 mix both
trail the index; only plain momentum beats it, and only because of 2019–26.
The survivor-only test overstated the defensive version by ~5 points a year.
Details: `quantconnect/README.md`.
