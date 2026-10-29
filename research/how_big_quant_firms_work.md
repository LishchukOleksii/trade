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
