"""Backtest the strategy on historical OpenInsider filings.

    python backtest.py --days 730 --capital 100

Two outputs:
  1. Event study: the average return of EVERY signal over the holding period,
     minus the S&P 500 (SPY) over the same days, grouped by score. This tells
     you whether the score actually separates good signals from bad ones.
  2. Portfolio simulation: what a €100 account following the exact rules in
     config.py (max positions, stop-loss, costs) would have done.

No look-ahead: positions open at the next trading day's OPEN after the filing
timestamp, never on the insider's own trade date.
"""
import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import yfinance as yf

import config
from data_sources import fetch_openinsider_range
from signals import score_trades

logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # silence delisted-ticker noise

COST_IN = 1 +config.FX_FEE_PCT + config.SLIPPAGE_PCT
COST_OUT = 1 - config.FX_FEE_PCT - config.SLIPPAGE_PCT


def load_history(days: int, refresh: bool) -> pd.DataFrame:
    cache = config.DATA_DIR / f"insider_history_{days}d.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, parse_dates=["filed", "traded"])
    print(f"Downloading {days} days of insider purchases from OpenInsider...")
    end = pd.Timestamp.now().normalize()
    df = fetch_openinsider_range(end - pd.Timedelta(days=days), end)
    df.to_csv(cache, index=False)
    return df


def load_prices(tickers: list[str], start, end, batch: int = 40) -> dict[str, pd.DataFrame]:
    """Daily OHLC per ticker, cached in data/prices/ so reruns don't hit Yahoo again.

    Yahoo rate-limits big requests, so tickers are fetched in small batches with
    pauses, and batches that get rate-limited are retried after a longer wait.
    """
    cache_dir = config.DATA_DIR / "prices"
    cache_dir.mkdir(exist_ok=True)
    missing_file = cache_dir / "_no_data.txt"
    no_data = set(missing_file.read_text().split()) if missing_file.exists() else set()
    # Start date each file was downloaded from: a stock listed in 2015 never has
    # 2004 data, so its first bar alone can't tell us whether the cache is complete.
    meta_file = cache_dir / "_requested_start.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}

    out, todo = {}, []
    for t in tickers:
        f = cache_dir / f"{t}.csv"
        if f.exists():
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            covers = (d.index.min() <= start + pd.Timedelta(days=7)
                      or pd.Timestamp(meta.get(t, "2100-01-01")) <= start)
            if "Volume" in d and covers and \
               d.index.max() >= pd.Timestamp.now().normalize() - pd.Timedelta(days=4):
                out[t] = d
                continue
        if t not in no_data:
            todo.append(t)

    print(f"Prices: {len(out)} cached, {len(todo)} to download")
    for n in range(0, len(todo), batch):
        chunk = todo[n:n + batch]
        for attempt in range(4):
            raw = yf.download(chunk, start=start, end=end, auto_adjust=True,
                              group_by="ticker", progress=False, threads=False)
            got = 0
            for t in chunk:
                try:
                    d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
                except KeyError:
                    continue
                if len(d) > 5:
                    d.to_csv(cache_dir / f"{t}.csv")
                    meta[t] = f"{start:%Y-%m-%d}"
                    out[t] = d
                    got += 1
            if got or attempt == 3:
                break
            wait = 30 * (attempt + 1)
            print(f"  batch {n // batch + 1}: nothing returned (rate limit?), waiting {wait}s")
            time.sleep(wait)
        no_data |= {t for t in chunk if t not in out and got}  # only trust "no data" from a working batch
        print(f"  {min(n + batch, len(todo))}/{len(todo)} downloaded")
        meta_file.write_text(json.dumps(meta))
        missing_file.write_text("\n".join(sorted(no_data)))
        time.sleep(2)
    missing_file.write_text("\n".join(sorted(no_data)))
    return out


def entry_index(bars: pd.DataFrame, filed: pd.Timestamp):
    """Index of the first trading day strictly after the filing date."""
    i = bars.index.searchsorted(filed.normalize() + pd.Timedelta(days=1))
    return i if i < len(bars) else None


def simulate_trade(bars: pd.DataFrame, i: int):
    """Follow one position from bar i until an exit rule fires. Returns (exit_i, exit_price, reason)."""
    entry = bars["Open"].iloc[i]
    stop = entry * (1 - config.STOP_LOSS_PCT)
    target = entry * (1 + config.TAKE_PROFIT_PCT) if config.TAKE_PROFIT_PCT else np.inf
    deadline = bars.index[i] + pd.Timedelta(days=config.HOLD_DAYS)
    for j in range(i, len(bars)):
        bar = bars.iloc[j]
        if j > i and bar["Open"] <= stop:          # gapped through the stop
            return j, bar["Open"], "stop"
        if bar["Low"] <= stop:
            return j, stop, "stop"
        if bar["High"] >= target:
            return j, max(target, bar["Open"]) if j > i else target, "target"
        if bars.index[j] >= deadline:
            return j, bar["Close"], "time"
    return None  # still open at the end of the data


def event_study(signals: pd.DataFrame, prices: dict, spy: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, s in signals.iterrows():
        bars = prices.get(s["ticker"])
        if bars is None:
            continue
        i = entry_index(bars, s["filed"])
        if i is None:
            continue
        res = simulate_trade(bars, i)
        if res is None:
            continue
        j, px, reason = res
        entry = bars["Open"].iloc[i]
        ret = px * COST_OUT / (entry * COST_IN) - 1
        d0, d1 = bars.index[i], bars.index[j]
        spy_win = spy.loc[d0:d1]
        spy_ret = spy_win["Close"].iloc[-1] / spy_win["Open"].iloc[0] - 1 if len(spy_win) else 0.0
        rows.append({**s.to_dict(), "entry_date": d0, "exit_date": d1,
                     "entry_px": entry, "exit_px": px, "reason": reason,
                     "ret": ret, "spy_ret": spy_ret, "excess": ret - spy_ret})
    return pd.DataFrame(rows)


def portfolio(trades: pd.DataFrame, capital: float, spy: pd.DataFrame,
              idle_in_index: bool = False, core: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay trades with a position limit: take the best-scored signals while slots are free.

    idle_in_index: money not in an insider pick sits in the index (SPY) instead of cash.
    core:          fraction of capital that always stays in the index; only the rest
                   (the "satellite") follows insider signals.
    """
    trades = trades[trades["score"] >= config.MIN_SCORE].sort_values(["entry_date", "score"],
                                                                     ascending=[True, False])
    core_value, capital = capital * core, capital * (1 - core)
    cash, open_pos, taken, curve = capital, [], [], []
    days = spy.index[spy.index >= trades["entry_date"].min()] if len(trades) else spy.index
    by_day = {d: g for d, g in trades.groupby("entry_date")}
    index_ret = spy["Close"].pct_change().reindex(days).fillna(0.0)
    for n, day in enumerate(days):
        growth = 1 + (index_ret.loc[day] if n else spy["Close"].loc[day] / spy["Open"].loc[day] - 1)
        core_value *= growth
        if idle_in_index:
            cash *= growth
        # Close positions whose exit date has arrived.
        still = []
        for p in open_pos:
            if p["exit_date"] <= day:
                cash += p["eur"] * (1 + p["ret"])
            else:
                still.append(p)
        open_pos = still
        # Open new ones.
        held = {p["ticker"] for p in open_pos}
        for _, t in by_day.get(day, pd.DataFrame()).iterrows():
            if len(open_pos) >= config.MAX_POSITIONS or t["ticker"] in held:
                continue
            equity = cash + sum(p["eur"] for p in open_pos)
            eur = min(cash, equity / config.MAX_POSITIONS)
            if eur < 1:
                break
            cash -= eur
            p = {**t.to_dict(), "eur": eur}
            open_pos.append(p)
            taken.append(p)
            held.add(t["ticker"])
        curve.append({"date": day, "equity": core_value + cash + sum(p["eur"] for p in open_pos)})
    return pd.DataFrame(curve).set_index("date"), pd.DataFrame(taken)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=730, help="how far back to test")
    ap.add_argument("--capital", type=float, default=100.0)
    ap.add_argument("--refresh", action="store_true", help="re-download filings")
    ap.add_argument("--idle-in-index", action="store_true", help="keep unused cash in SPY")
    ap.add_argument("--core", type=float, default=0.0, help="fraction always held in SPY, e.g. 0.8")
    args = ap.parse_args()

    raw = load_history(args.days, args.refresh)
    signals = score_trades(raw)
    print(f"{len(raw)} insider purchases -> {len(signals)} filtered signals")
    if signals.empty:
        return

    start = signals["filed"].min() - pd.Timedelta(days=5)
    end = pd.Timestamp.now() + pd.Timedelta(days=1)
    prices = load_prices(["SPY"] + sorted(signals["ticker"].unique()), start, end)
    if "SPY" not in prices:
        raise SystemExit("Could not download SPY (Yahoo rate limit?). Wait a few minutes and rerun; "
                         "already-downloaded prices are cached.")
    spy = prices.pop("SPY")

    trades = event_study(signals, prices, spy)
    if trades.empty:
        print("No completed trades in the test window.")
        return
    trades.to_csv(config.DATA_DIR / "backtest_all_signals.csv", index=False)

    print("\n=== Event study: every signal, after costs ===")
    trades["bucket"] = pd.cut(trades["score"], [-np.inf, 2, 3, 4, 5, np.inf],
                              labels=["<2", "2-3", "3-4", "4-5", "5+"])
    summary = trades.groupby("bucket", observed=True).agg(
        n=("ret", "size"), avg_ret=("ret", "mean"), avg_excess=("excess", "mean"),
        win_rate=("ret", lambda r: (r > 0).mean()))
    print((summary.assign(avg_ret=lambda d: d.avg_ret.map("{:+.2%}".format),
                          avg_excess=lambda d: d.avg_excess.map("{:+.2%}".format),
                          win_rate=lambda d: d.win_rate.map("{:.0%}".format))).to_string())
    print("Exit reasons:", trades["reason"].value_counts().to_dict())

    print("\n=== Variants vs SPY (same trades, same period) ===")
    print(f"  {'variant':34} {'final €':>8} {'return':>8} {'per year':>8} {'max DD':>7}")
    variants = [("insider picks, idle cash in cash", False, 0.0),
                ("insider picks, idle cash in SPY", True, 0.0),
                ("50% SPY core + 50% insider", True, 0.5),
                ("80% SPY core + 20% insider", True, 0.8),
                ("100% SPY (benchmark)", True, 1.0)]
    for name, idle, core in variants:
        c, _ = portfolio(trades, args.capital, spy, idle_in_index=idle, core=core)
        e = c["equity"]
        yrs = max((e.index[-1] - e.index[0]).days / 365.25, 1e-9)
        tot = e.iloc[-1] / args.capital - 1
        print(f"  {name:34} {e.iloc[-1]:8.2f} {tot:+8.1%} {(1 + tot) ** (1 / yrs) - 1:+8.1%} "
              f"{(e / e.cummax() - 1).min():7.1%}")

    curve, taken = portfolio(trades, args.capital, spy, idle_in_index=args.idle_in_index,
                             core=args.core)
    eq = curve["equity"]
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total = eq.iloc[-1] / args.capital - 1
    dd = (eq / eq.cummax() - 1).min()
    spy_tot = spy["Close"].loc[eq.index[-1]] / spy["Open"].loc[eq.index[0]] - 1

    print(f"\n=== Portfolio: €{args.capital:.0f}, max {config.MAX_POSITIONS} positions, "
          f"min score {config.MIN_SCORE} ===")
    print(f"Period:         {eq.index[0].date()} -> {eq.index[-1].date()}")
    print(f"Trades taken:   {len(taken)}  (win rate {(taken['ret'] > 0).mean():.0%})")
    print(f"Final equity:   €{eq.iloc[-1]:.2f}")
    print(f"Total return:   {total:+.1%}   (SPY {spy_tot:+.1%})")
    print(f"Annualised:     {(1 + total) ** (1 / years) - 1:+.1%}")
    print(f"Max drawdown:   {dd:.1%}")
    print("Note: open positions are valued at cost; FX moves EUR/USD are ignored.")

    taken.to_csv(config.DATA_DIR / "backtest_portfolio_trades.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        spy_curve = spy["Close"].loc[eq.index] / spy["Open"].loc[eq.index[0]] * args.capital
        ax = eq.plot(label="Strategy", figsize=(10, 5))
        spy_curve.plot(ax=ax, label="SPY buy & hold", alpha=0.7)
        ax.set_ylabel("€"); ax.legend(); ax.set_title("Insider copy strategy backtest")
        plt.tight_layout(); plt.savefig(config.DATA_DIR / "backtest.png", dpi=120)
        print(f"Chart saved to data/backtest.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
