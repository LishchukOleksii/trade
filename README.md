# insider-bot

Copies open-market stock purchases by company insiders (CEOs, CFOs, directors),
filed with the SEC on Form 4 within 2 days of the trade, and trades them
automatically on Trading 212. Congress trades from Quiver can be added as a
bonus signal.

**Not financial advice.** Research on copying insiders and politicians is mixed;
treat the first €100 as a test of the code, not as income.

## How it works

1. **Data** (`data_sources.py`): scrapes insider purchases ≥ $25k from
   OpenInsider (free, no key). Optional: Congress purchases from Quiver.
2. **Score** (`signals.py`): each stock gets points for
   - who bought (CEO/President 2, CFO 1.5, director 1, 10% owner fund 0.3)
   - how much (log scale, max 3)
   - conviction (how much the insider grew their own stake, max 2)
   - cluster (several different insiders buying within 14 days, max 3)
   - Congress bought it too (+1.5)
3. **Rules** (`config.py`): buy stocks ≥ $10 scoring ≥ 3, filed in the last
   3 days, max 5 positions (~€20 each), sell after 30 days or at −25% (crash stop).
4. **Execute** (`broker_t212.py`, `live.py`): market orders through the
   Trading 212 API, fractional shares, demo account by default.

## Trend bot (`trend_bot.py`)

Learns **long-term patterns** from years of history and is judged **a week at a
time**. Its own €1,000 (`TREND_BUDGET`), up to 10 S&P 500 stocks.

- **Features (slow on purpose):** 3-, 6- and 12-month momentum (skipping the
  last month), change in momentum, distance to the 52-week high and to the
  200-day average, 6-month volatility, beta, size, volume trend.
- **Trained on existing data:** `python trend_backtest.py` replays 2013 →
  today on the price files in `data/prices/` (add `--download` to fetch them)
  with exactly the live rules, and saves `data/trend_model.json`. The live bot
  starts from it and keeps learning every day from what happened a week later
  (memory half-life ~5 years, so long-term patterns dominate).
- **Reward minus an overhold penalty:**
  `score = expected return next week − 0.05% × (days held − 5)`, counted only
  after the first week. A stale holding has to keep earning its place: the
  longer it is held, the easier it is for a better stock to replace it. A swap
  still has to beat the switching cost (0.5%) + 0.1%.
- Decides once a day (first run after the open); −15% stop-loss on every run;
  at most 1 swap a day. Buying from cash spreads the round-trip cost over ~4
  weeks (`TREND_EXPECTED_HOLD_WEEKS`), so it stays invested.

Before 2026-11-27 this bot held the Nasdaq-100 ETF or cash on a 200-day rule
(results in `quant.py`); the new version sells that ETF on its first run.

## Following the bots

- `data/PORTFOLIO.md`: what each bot holds now (shares, invested, value,
  profit/loss) and every trade it has made. Refreshed after every cloud run.
- `data/PERFORMANCE.md`: daily scoreboard vs the S&P 500 and Nasdaq-100.
- The Trading 212 app (Practice account) shows the same positions and orders,
  but not which bot made them.

## Momentum bot (`momentum_bot.py`)

**Intraday**: rides the next hour's moves and never holds overnight. Its own
€1,000 (`MOMENTUM_BUDGET`), up to 5 stocks.

- **Stocks:** each morning, the 150 most volatile S&P 500 stocks among those
  trading ≥ $100M a day (big moves are needed to beat the costs).
- **Features (5-minute bars, every 15 minutes):** return over the last 15 and
  60 minutes and since the open, overnight gap, yesterday's return, distance
  to VWAP, volume vs the usual volume by this time of day, position in the
  day's range, break of the first 30 minutes' high, 1-hour volatility, 20-day
  momentum, size. Measured in standard deviations (capped at 3), so the size
  of a move counts.
- **Waiting penalty:** `score of a holding = expected return next hour −
  0.1% × hours held`. Waiting costs points from the first minute.
- Buys only when the expected hour beats a round trip (0.5%) + 0.1%; no buys in
  the first 30 minutes or the last hour; −3% stop on every run; sells
  everything in the last 25 minutes.
- **Learns every run** from the snapshots whose hour is over.
  `python momentum_backtest.py` replays Yahoo's last 60 days of 5-minute bars
  with the same rules and saves `data/momentum_model.json`.
- **Expect few trades.** A buy and a sell cost ~0.5% on a EUR account, while a
  big stock rarely moves that much more than the market in an hour. The bot
  only trades when its prediction beats that, so most hours it waits. A USD
  balance in Trading 212 removes the 0.15% FX fee each way (set
  `FX_FEE_PCT = 0` then), which roughly halves the bar.

Before 2026-11-27 this bot held the 10 S&P 500 stocks with the best 12-month
return, re-ranked monthly (results in `momentum.py`); the new version sells
them on its first run.

`runner.py` keeps the bots running during US market hours: all four bots every
15 minutes (the trend bot decides once a day, the others whenever there is
something worth the costs). It knows the US market holidays and early closes
(`market_hours.py`), so no orders are sent while the market is shut.
Task Scheduler starts `run_daily.bat` at 14:00 on weekdays; the runner waits
for the US open and exits after the close. Before this, `run_daily.bat` ran all three bots once a day at 16:00 (Task Scheduler task
"insider-bot daily"). Delete a line in it to stop that bot.

## Learning bot (`learning_bot.py`)

A fourth bot with its own €1,000 (`LEARNING_BUDGET`) that trades through the
week instead of once a month. It combines the insider signal with short-term
momentum and keeps learning from its results.

- **Candidates:** stocks insiders bought in the last 30 days (same OpenInsider
  data and score as the insider bot), at least $5 **today** and $2M traded a
  day, plus whatever it holds.
- **Prediction:** each stock's return over the next 5 trading days minus the
  S&P 500, from 15 features: insider score, cluster, $ size, freshness,
  seniority, a fading "fresh and strong" signal, and 1-day/1-week/1-month/
  3-month returns, distance to the 20-day high, trend, volume surge,
  volatility and size. Features are ranked among the day's candidates.
- **Trading (every 15 minutes):** it sells a holding expected to lose money,
  fills empty slots with stocks expected to beat a round trip's cost, and
  **swaps** its weakest holding for a better stock whenever the expected gain
  beats the cost of switching (0.5%) plus a 0.25% margin. At most 3 swaps a
  day; −10% stop-loss on every run; nothing bought today is sold today except
  by the stop.
- **Learning:** 5 trading days after each snapshot it sees what really
  happened to every candidate (not only the ones it bought) and updates its
  weights (Bayesian linear regression; old lessons fade with a one-year
  half-life). It decides with one random draw of weights per day (Thompson
  sampling): while unsure it tries different stocks, as evidence piles up it
  settles on what works. This is a contextual bandit, the simplest kind of
  reinforcement learning. If the data shows no edge, its predictions shrink
  toward zero and it trades less, because fewer swaps beat the costs.
- **Files:** `data/learning_state.json` (cash, positions, model),
  `data/learning_observations.csv` (what it looked at and the outcomes),
  `data/learning_log.csv` (orders).

**Pre-train it first** (on your computer, uses the cached insider history):

```bash
python learning_backtest.py --days 730
```

This replays the last 2 years with exactly the live rules (decide at the
close, trade at the next open, costs on every trade) and compares the learning
version with a "best guess" version, a never-learning version, SPY and IWM.
It prints how well the predictions ranked next week's winners (IC), what the
model learned per feature, and saves `data/learning_model.json`. Commit that
file and the live bot starts from it instead of the built-in guesses in
`learning_core.PRIOR`. Read the two halves separately: a version that only
wins in one half is probably luck.

`python learning_bot.py` alone is a dry run: it shows today's predictions and
the trades it would make.

## Setup (Windows)

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the keys. In the Trading 212 app:
switch to **Practice** mode → Settings → API (Beta) → Generate API key. You get a
key and a secret; put both in `.env` and keep `T212_ENV=demo`.

## Use

```bash
python signals_today.py
```
Shows today's scored signals. No keys needed.

```bash
python backtest.py --days 730
```
Tests the rules on the last 2 years. Prints the average return per score
bucket versus SPY, and a €100 portfolio simulation. Writes CSVs and
`data/backtest.png`. Prices are cached in `data/prices/`, so reruns are fast.

```bash
python live.py
```
Dry run against your account: shows what it would sell and buy.

```bash
python live.py --execute
```
Places the orders (on the demo account while `T212_ENV=demo`).

Run `live.py --execute` once a day, e.g. with Windows Task Scheduler at
16:00 CET (after US filings from the previous evening, before the US open
at 15:30 CET orders queue until the open). Stop-loss is only checked when the
script runs, so a daily run means a stop can be hit late.

## Going live

Only after a few weeks of demo trading that behaves as expected:

1. Generate a key in the **real-money** (Invest) account, put it in `.env`,
   set `T212_ENV=live`.
2. `python live.py --execute --i-understand-this-is-real-money`

## Backtest results (Oct 2024 – Oct 2026, after costs)

| Rules | Return | SPY |
|---|---|---|
| First version: $3 min price, 12% stop, +30% take-profit | −18.4% | +35.0% |
| Current defaults: $10 min price, 25% stop, no take-profit | +9.4% (max drawdown −19%) | +35.0% |

Per signal (30-day hold, no stop), average return minus SPY:
all signals −0.05%, stocks ≥ $10 +0.39%, clusters of 3+ insiders +0.07%,
CEO/President buys −0.84%. A tight stop-loss cost about 0.6% per trade.

**So far the edge is not there.** Insider buys are public 2 days after the
trade, and the market seems to price most of it in. The score buckets don't
rank signals reliably either (3–4 did best, 5+ did not). Treat this as a
working framework to experiment with, not a strategy that has been shown to beat an index fund.

## Feature research (`research.py`, Oct 2022 – Sep 2026)

10,197 signals, split by date: train (before Jul 2025) to look for rules,
test (after) to check them. Return = 21 trading days after the filing, after costs.

- All signals vs SPY: train −0.96%, test +1.17% per trade. Against the
  small-cap index (IWM) it's ≈ 0% in both, so copying insiders behaved like
  holding small caps, nothing more.
- No feature was reliable in both periods: momentum, 52-week-high distance,
  volatility, sector, liquidity, filing delay, the insider's own past track
  record, the company's past track record, market trend, the existing score.
- The best-looking rules ("bought far below the 52-week high", "CFO buys")
  had positive averages but t-stats near 0. A handful of big winners carried
  them, and the typical trade lost to SPY.
- About 90 buckets were tested, so a few would look good by pure chance.
  Nothing passed that bar.

Conclusion: no filter was added to the live bot.

## Analyst study (`analyst.py`, 2012 – 2026)

168,173 analyst actions (ratings and price targets, Yahoo Finance) on current
S&P 500 stocks, bought at the next day's open. Train before 2022, test after.
Every signal (upgrades, downgrades, buy initiations, price-target raises or
cuts of any size, 3+ raises in a week, ≥30% upside to target) landed within
about ±0.3% of the "all actions" baseline. None was significant or consistent
in both periods. Over 1 week the ~0.5% round-trip cost (FX fee + slippage)
alone outweighs any effect. Caveat: only today's S&P 500 members are included.

## Momentum stock model (`momentum.py`, 2013 – 2026)

Each month, hold the S&P 500 stocks with the best 12-month return (skipping
the last month), only choosing among stocks already in the index on that day.

| Model (after costs) | €100 → | per year | max drop |
|---|---|---|---|
| S&P 500 | €665 | +14.7% | −34% |
| Momentum, top 10, monthly re-rank | €1,296 | +20.4% | −41% |
| Momentum, top 10, sell on trend break / 20% stop | €410 | +10.8% | −43% |

- Monthly momentum beat the S&P 500 at every size tested (5–50 stocks) and
  in both halves (2013–18 and 2019–26), with about twice the volatility.
- Selling on trend breaks or trailing stops hurt: it cut winners during
  normal pullbacks.
- Most of the gain came from a few huge winners: without NVDA, PLTR, AMD
  and MU it fell to +11.8%/yr.
- The first version of the test was wrong (+48%/yr) because it could buy stocks
  before they joined the index. Stocks later removed from the index are still
  missing, which flatters the results.

## Things to tune

- Run the backtest, look at which score buckets beat SPY, and set
  `MIN_SCORE` accordingly. Changing rules until the backtest looks good
  overfits; keep some recent months aside to check.
- `HOLD_DAYS`, `STOP_LOSS_PCT`, `TAKE_PROFIT_PCT`, `MAX_POSITIONS` in `config.py`.
- With €100 the 0.15% FX fee is ~€0.03 per €20 order each way. Holding a USD
  balance in Trading 212 avoids it.

## Files

| File | What it does |
|---|---|
| `config.py` | All settings |
| `data_sources.py` | OpenInsider scraper, Quiver client |
| `signals.py` | Scoring |
| `backtest.py` | Event study + portfolio simulation |
| `broker_t212.py` | Trading 212 API client |
| `live.py` | Daily trading run |
| `signals_today.py` | Print today's signals |
| `learning_core.py` | Learning bot: features, learner, swap rule (shared by live and backtest) |
| `learning_bot.py` | Learning bot: live run |
| `learning_backtest.py` | Learning bot: backtest and pre-training |
| `market_hours.py` | US trading days, holidays and early closes |
| `bot_engine.py` | Books, orders and market data shared by the trend and momentum bots |
| `trend_bot.py`, `trend_backtest.py` | Trend bot: live run; backtest and pre-training |
| `momentum_bot.py`, `momentum_backtest.py` | Momentum bot: live run; backtest and pre-training |
| `data/state.json` | Positions the bot opened (it never sells anything else) |
| `data/trade_log.csv` | Every buy/sell the bot made or would have made |
