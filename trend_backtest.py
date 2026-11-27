"""Backtest and pre-train the trend bot on the S&P 500's price history (2013 -> today).

    python trend_backtest.py               # uses the price files in data/prices/
    python trend_backtest.py --download    # first fetch missing or stale price files from Yahoo

Replays every trading day with exactly the live trend bot's rules (trend_bot.py
features, learning_core.decide with the overhold penalty): decide at the close
on long-term features, trade at the next open, SIDE_COST on every buy and sell,
stop-loss on the day's low, learn from each day's stocks a week later. Only
stocks already in the S&P 500 on that day are used (Wikipedia "Date added").

Versions: learning (the live bot), best guess (no exploring), no learning
(starting beliefs only), each vs buying and holding SPY. Writes
data/trend_model.json, which the live bot starts from: about 13 years of
weekly lessons instead of guesses.

Caveat (as in momentum.py): stocks that were in the index but later removed are
missing from the free data, which flatters every long-only result. Compare the
versions with each other and with SPY over the same days, and read both halves.
"""
import argparse

import numpy as np
import pandas as pd

import backtest as bt
import config
import learning_backtest as lbt
import learning_core as lc
import trend_bot as tb
from momentum import membership

START = pd.Timestamp("2013-01-01")   # results start; the year before is lookback for 12-month momentum
CFG = {"features": tb.FEATURES, "prior": tb.PRIOR, "n_pos": config.TREND_POSITIONS,
       "stop": config.TREND_STOP_PCT, "max_swaps": config.TREND_MAX_SWAPS_PER_DAY, "horizon": tb.H,
       "penalty": config.TREND_PENALTY_PER_DAY, "free": config.TREND_FREE_DAYS, "drift": tb.WEEK_DRIFT,
       "edge": config.TREND_MIN_EDGE, "hold_periods": config.TREND_EXPECTED_HOLD_WEEKS, "penalty_to_cash": False,
       "half_life": config.TREND_HALF_LIFE_DAYS, "cap": config.TREND_LESSONS_PER_DAY, "draw_days": 5}


def build(download: bool) -> dict:
    tickers = [lc.yahoo(s) for s in pd.read_csv(config.DATA_DIR / "sp500.csv")["Symbol"].astype(str)]
    if download:
        bt.load_prices(tickers + ["SPY"], START - pd.Timedelta(days=420), pd.Timestamp.now() + pd.Timedelta(days=1))
    frames = {}
    for t in tickers + ["SPY"]:
        f = config.DATA_DIR / "prices" / f"{t}.csv"
        if f.exists():
            frames[t] = pd.read_csv(f, index_col=0, parse_dates=True)
    if "SPY" not in frames:
        raise SystemExit("No data/prices/SPY.csv. Run with --download (or momentum.py's data step) first.")
    days = frames["SPY"].index[frames["SPY"].index >= START - pd.Timedelta(days=420)]
    stocks = [t for t in frames if t != "SPY" and "Volume" in frames[t]]
    O, L, C, V = (pd.DataFrame({t: frames[t][k] for t in stocks}).reindex(days) for k in ("Open", "Low", "Close", "Volume"))
    spy = frames["SPY"].reindex(days)
    print(f"{len(stocks)} S&P 500 stocks with prices, {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d}")

    f = tb.panel(C, V, spy["Close"])
    Cf = C.ffill(limit=3)
    fwd = Cf.shift(-tb.H) / O.shift(-1) - 1
    excess = fwd.sub(spy["Close"].shift(-tb.H) / spy["Open"].shift(-1) - 1, axis=0)
    member = membership(days, stocks)
    sim = days[days >= START]

    def universe(day, held):
        today = member.loc[day]
        return tb.rows(f, day, list(today.index[today.to_numpy()]), held)

    return dict(sim=sim, O=O, L=L, C=Cf, excess=excess, universe=universe, spy=spy, iwm=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch missing/stale price files from Yahoo first")
    ap.add_argument("--no-save", action="store_true", help="don't write data/trend_model.json")
    args = ap.parse_args()
    ctx = build(args.download)
    res = lbt.run_variants(ctx, CFG)
    lbt.report(res, ctx, title="Trend bot (long-term features, weekly horizon)", model_file=tb.MODEL_FILE,
               features=tb.FEATURES, prior=tb.PRIOR, save=not args.no_save, cfg=CFG,
               csv_name="trend_backtest.csv", png_name="trend_backtest.png")


if __name__ == "__main__":
    main()
