"""Trend bot: long-term patterns learned from years of S&P 500 history, judged a week at a time.

    python trend_bot.py              # dry run: shows its predictions and what it would trade
    python trend_bot.py --execute    # places orders on the account in T212_ENV (demo by default)

What it looks at: only slow, long-term features of each S&P 500 stock
(3-, 6- and 12-month momentum skipping the last month, change in momentum,
distance to the 52-week high, distance to the 200-day average, 6-month
volatility, beta, size, volume trend). What it predicts: the next week's
return minus the S&P 500. The model is trained on the price history the
research scripts downloaded (trend_backtest.py, 2012 -> today) and keeps
learning every day from what really happened a week later.

How it decides (once a day, on the first run after the open; the stop-loss
is checked on every run):

    score of a stock it could buy = expected return over the week
    score of a stock it holds     = expected return over the week
                                    - TREND_PENALTY_PER_DAY x (days held - TREND_FREE_DAYS)

The second term is the penalty for overholding: after a week a holding has to
keep earning its place, or it is sold or swapped for something better. Swaps
happen only when the better stock wins by more than the trading costs.

The older version of this bot (Nasdaq-100 ETF vs cash on a 200-day rule) is
sold automatically on the first run; its books carry over. State in
data/trend_state.json, orders in data/trend_log.csv, unlearned snapshots in
data/trend_observations.csv, pre-trained model in data/trend_model.json.
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

import bot_engine as be
import config
import learning_core as lc
from broker_t212 import Trading212

FEATURES = ["mom_3m", "mom_6m", "mom_12m", "chmom", "high52", "trend_200",
            "vol_6m", "beta", "dollar_vol", "vol_trend"]
# Starting beliefs (top-ranked vs middle stock, extra return per week), small on purpose:
# 12-1 month momentum and nearness to the 52-week high from the literature. Pre-training
# on history (trend_backtest.py) replaces them.
PRIOR = {"mom_12m": 0.002, "mom_6m": 0.001, "high52": 0.001, "trend_200": 0.0005, "vol_6m": -0.0005}
H = config.TREND_HORIZON_DAYS
MODEL_FILE = config.DATA_DIR / "trend_model.json"
OBS_FILE = config.DATA_DIR / "trend_observations.csv"
WEEK_DRIFT = 0.0015  # the market's usual return over a week (~8%/yr), to compare a stock with cash


def panel(C: pd.DataFrame, V: pd.DataFrame, spy: pd.Series) -> dict[str, pd.DataFrame]:
    """Long-term features for every stock and day (days x tickers), known at that day's close."""
    C = C.ffill(limit=3)
    V = V.fillna(0.0)
    R = C.pct_change(fill_method=None)
    m = spy.reindex(C.index).pct_change(fill_method=None)
    dollar = (C * V).rolling(21).mean()
    f = {
        "mom_3m": C.shift(21) / C.shift(63) - 1,
        "mom_6m": C.shift(21) / C.shift(126) - 1,
        "mom_12m": C.shift(21) / C.shift(252) - 1,
        "high52": C / C.rolling(252).max(),
        "trend_200": C / C.rolling(200).mean() - 1,
        "vol_6m": R.rolling(126).std(),
        "dollar_vol": np.log10(dollar.where(dollar > 0)),
        "vol_trend": V.rolling(21).mean() / V.rolling(126).mean().replace(0, np.nan),
    }
    f["chmom"] = f["mom_6m"] - (C.shift(126) / C.shift(252) - 1)
    cov = R.mul(m, axis=0).rolling(126).mean() - R.rolling(126).mean().mul(m.rolling(126).mean(), axis=0)
    f["beta"] = cov.div(m.rolling(126).var(ddof=0), axis=0)
    f["close"], f["dollar_volume"] = C, dollar
    return f


def rows(f: dict, day, tickers, held=()) -> pd.DataFrame:
    """Raw features at `day` for tradable stocks (price, liquidity, a year of history) + holdings."""
    X = pd.DataFrame({k: (f[k].loc[day] if day in f[k].index else pd.Series(dtype=float)).reindex(list(tickers))
                      for k in FEATURES + ["close", "dollar_volume"]})
    ok = (X["close"] >= config.LEARNING_MIN_PRICE) & (X["dollar_volume"] >= config.TREND_MIN_DOLLAR_VOLUME) \
        & X["mom_12m"].notna()
    return X[ok | X.index.isin(list(held))]


def legacy(old: dict) -> dict:
    """The old trend bot held one ETF."""
    return {old["holding"]: {}} if old.get("holding") else {}


def load_obs() -> pd.DataFrame:
    return pd.read_csv(OBS_FILE, dtype={"ticker": str}) if OBS_FILE.exists() else pd.DataFrame(
        columns=["asof", "ticker"] + FEATURES)


def run(execute: bool):
    bot = Trading212()
    books = be.Books("Trend bot", "trend_state.json", "trend_log.csv", config.TREND_BUDGET, config.TREND_POSITIONS)
    state = books.load(legacy)
    now = datetime.now(be.NY)
    today = now.date()
    print(f"== Trend bot {'EXECUTING' if execute else 'DRY RUN'} on Trading 212 {bot.env.upper()}, {today} ==")

    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    mine = state["positions"]
    books.sell_legacy(bot, state, positions, execute)
    books.forget_unfilled(state, positions, now, execute)
    books.stops(bot, state, positions, config.TREND_STOP_PCT, execute)
    if execute:
        books.save(state)
    if state.get("day") == today.isoformat():
        print("Already decided today (once a day, on the first run after the open).")
        return
    if state["legacy"]:
        print("Waiting for the old position to be sold before buying anything new.")
        return

    # Data: two years of daily bars for the S&P 500 (shared with the momentum bot's download).
    model = be.load_model(state, MODEL_FILE, FEATURES, PRIOR, half_life=config.TREND_HALF_LIFE_DAYS)
    held_syms = [i["symbol"] for i in mine.values()]
    names = {lc.yahoo(s): s for s in set(be.sp500_symbols()) | set(held_syms)}
    bars = be.daily_bars(list(names) + ["SPY"], today)
    if "SPY" not in bars:
        raise RuntimeError("no SPY prices from Yahoo")
    sessions = bars["SPY"].index
    f = panel(be.wide(bars, names, "Close", sessions), be.wide(bars, names, "Volume", sessions),
              bars["SPY"]["Close"])
    asof = sessions[-1]

    # Learn from last week's snapshots, then today's.
    obs = be.learn_daily(load_obs(), model, state, bars, names, H, FEATURES, cap=config.TREND_LESSONS_PER_DAY)
    snap = rows(f, asof, names.values(), held_syms)
    obs = pd.concat([obs[obs["asof"] != f"{asof:%Y-%m-%d}"],
                     snap[FEATURES].reset_index(names="ticker").assign(asof=f"{asof:%Y-%m-%d}")],
                    ignore_index=True)

    R = lc.rank_features(snap, FEATURES)
    # one draw per week: no daily reshuffling
    w = model.sample(lc.week_rng(today), config.TREND_EXPLORE) if config.TREND_USE_LEARNED else model.w0
    pred = pd.Series(lc.design(R, FEATURES) @ w, index=R.index).sort_values(ascending=False)
    tmap = bot.us_ticker_map()
    blocked = be.blocked_symbols(pred.index, tmap, mine, positions)
    by_symbol = {i["symbol"]: t for t, i in mine.items()}
    held = {i["symbol"]: int(np.busday_count(i["entered"][:10], today)) for i in mine.values()}

    print(f"\n{len(pred)} S&P 500 stocks (features as of {asof:%Y-%m-%d} close). Best expected next week vs S&P 500:")
    for s, p in pred.head(6).items():
        print(f"  {s:6} {p:+.2%}{'  (not available)' if s in blocked else ''}")
    for s, d in held.items():
        if s in pred.index:
            pen = config.TREND_PENALTY_PER_DAY * max(0, d - config.TREND_FREE_DAYS)
            print(f"  held {s:6} {pred[s]:+.2%}, day {d}" + (f", overhold penalty {pen:.2%}" if pen else ""))

    sells, buys = lc.decide(pred.to_dict(), held, config.TREND_POSITIONS, swaps_left=config.TREND_MAX_SWAPS_PER_DAY,
                            blocked=blocked, penalty=config.TREND_PENALTY_PER_DAY, free=config.TREND_FREE_DAYS,
                            market_drift=WEEK_DRIFT, edge=config.TREND_MIN_EDGE,
                            hold_periods=config.TREND_EXPECTED_HOLD_WEEKS, penalty_to_cash=False)
    for sym, why in sells:
        t212 = by_symbol.get(sym)
        if t212 in positions:
            books.sell(bot, state, t212, positions[t212], why, execute)
    if buys:
        books.buy(bot, state, buys, tmap, positions, execute, now)
    if not sells and not buys:
        print("\nNothing worth the trading costs today.")
    if execute:
        state.update(day=today.isoformat(), model=model.to_dict(), cash=round(state["cash"], 2))
        books.save(state)
        obs.to_csv(OBS_FILE, index=False, float_format="%.6g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="actually place orders")
    ap.add_argument("--i-understand-this-is-real-money", dest="real_money", action="store_true")
    args = ap.parse_args()
    if args.execute and config.T212_ENV == "live" and not args.real_money:
        raise SystemExit("T212_ENV=live: add --i-understand-this-is-real-money to trade real funds.")
    run(args.execute)


if __name__ == "__main__":
    main()
