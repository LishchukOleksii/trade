"""A simple "follow the trend" stock model on S&P 500 stocks, 2013 - today.

    python momentum.py

Instead of selling after a fixed number of days, positions are held while
their trend is intact and sold when it breaks, the way trend-following and
momentum funds trade. Each variant below changes one thing, so you can see
what each rule adds.

Signal (Jegadeesh & Titman 1993): return over the last 12 months, skipping the
most recent month. Exit rules: close below the 100-day average, 20% below the
highest close since buying, or momentum rank no longer in the top 30%.
Market filter (Faber 2007): no new buys while SPY is below its 200-day average.
All settings come from those papers / common practice; none are tuned here.

Mechanics: decisions on each Friday's close, trades at the next open, costs
on every trade (FX fee + slippage from config.py). Idle cash earns the
short-term Treasury ETF (SHY).

Point-in-time universe: a stock can only be bought after the date it joined
the S&P 500 (Wikipedia "Date added"). Without that, the first version of this
test made +48%/yr by buying Carvana, AppLovin, Palantir etc. years before they
joined the index, i.e. picking from a list of future winners.

Remaining bias: stocks that were in the index but were later REMOVED (often
after falling) are missing, because free sources only list today's members.
That still flatters every long-only line here, so the fair yardstick is the
equal-weight line built from the same stocks, shown next to SPY.
"""
import numpy as np
import pandas as pd

import config

START = pd.Timestamp("2013-01-01")   # results start; 2012 is lookback
SPLIT_DATE = pd.Timestamp("2019-01-01")
COST = config.FX_FEE_PCT + config.SLIPPAGE_PCT  # per side
PERIODS = [
    ("2013-17 bull", "2013-01-01", "2017-12-31"),
    ("2018 Q4 sell-off year", "2018-01-01", "2018-12-31"),
    ("2019", "2019-01-01", "2019-12-31"),
    ("2020 covid", "2020-01-01", "2020-12-31"),
    ("2021", "2021-01-01", "2021-12-31"),
    ("2022 bear market", "2022-01-01", "2022-12-31"),
    ("2023-26 recent", "2023-01-01", "2026-12-31"),
]


def membership(index: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """True where the stock was already in the S&P 500 on that day (from Wikipedia's
    "Date added"). Without this the model could buy Carvana in 2023, two years before
    it joined the index, i.e. pick from a list of future winners."""
    sp = pd.read_csv(config.DATA_DIR / "sp500.csv")
    added = dict(zip(sp["Symbol"].str.replace(".", "-", regex=False), pd.to_datetime(sp["Date added"])))
    return pd.DataFrame({t: index >= added.get(t, pd.Timestamp("2100-01-01")) for t in columns},
                        index=index)


def load_matrix():
    tickers = pd.read_csv(config.DATA_DIR / "sp500.csv")["Symbol"].str.replace(".", "-", regex=False)
    close, open_ = {}, {}
    for t in list(tickers) + ["SPY", "SHY"]:
        f = config.DATA_DIR / "prices" / f"{t}.csv"
        if f.exists():
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            close[t], open_[t] = d["Close"], d["Open"]
    C, O = pd.DataFrame(close), pd.DataFrame(open_)
    days = C["SPY"].dropna().index
    C, O = C.reindex(days), O.reindex(days)
    C = C[C.index >= START - pd.Timedelta(days=420)]
    O = O.reindex(C.index)
    return C, O


def simulate(C, O, n_pos=10, mode="dynamic", market_filter=False, trail=0.20, exit_sma=100,
             keep_pct=0.70, entry_pct=0.90, point_in_time=True) -> tuple[pd.Series, pd.DataFrame]:
    """Weekly-decision portfolio. mode = 'fixed' (rebuild the top-N every month)
    or 'dynamic' (hold while the trend is intact, refill free slots weekly)."""
    stocks = [c for c in C.columns if c not in ("SPY", "SHY")]
    S = C[stocks]
    member = membership(S.index, stocks) if point_in_time else pd.DataFrame(True, S.index, stocks)
    mom = (S.shift(21) / S.shift(252) - 1).where(member)
    rank = mom.rank(axis=1, pct=True)  # ranked only among stocks in the index that day
    sma_exit = S.rolling(exit_sma).mean()
    sma200 = S.rolling(200).mean()
    spy_ok = C["SPY"] > C["SPY"].rolling(200).mean()
    cash_ret = C["SHY"].pct_change().fillna(0)
    ret = S.pct_change()
    days = C.index[C.index >= START]
    fridays = set(pd.Series(days, index=days).groupby(days.to_period("W")).max())
    month_ends = set(pd.Series(days, index=days).groupby(days.to_period("M")).max())

    equity, cash = 1.0, 1.0
    pos = {}       # ticker -> {"value", "entry", "peak"}
    pending = None
    trades, curve = [], []
    for k, day in enumerate(days):
        # 1. Execute last decision at today's open (prices moved overnight from yesterday's close).
        if pending is not None:
            sells, buys = pending
            for t in sells:
                p = pos.pop(t)
                gap = O.at[day, t] / C.at[days[k - 1], t] if pd.notna(O.at[day, t]) else 1.0
                proceeds = p["value"] * gap * (1 - COST)
                cash += proceeds
                trades.append({"ticker": t, "entry": p["entry"], "exit": day,
                               "ret": proceeds / p["cost"] - 1})
            total = cash + sum(p["value"] for p in pos.values())
            slot = total / n_pos
            for t in buys:
                if len(pos) >= n_pos or cash < slot * 0.5 or pd.isna(O.at[day, t]):
                    continue
                amt = min(slot, cash)
                cash -= amt
                # bought at the open: today's return counts from open to close
                pos[t] = {"value": amt * (1 - COST) * C.at[day, t] / O.at[day, t],
                          "cost": amt, "entry": day, "peak": C.at[day, t], "skip": True}
            pending = None
        # 2. Mark to market.
        cash *= 1 + cash_ret.at[day]
        for t, p in pos.items():
            if p.pop("skip", False):
                continue
            r = ret.at[day, t]
            p["value"] *= 1 + (0 if pd.isna(r) else r)
            p["peak"] = max(p["peak"], C.at[day, t]) if pd.notna(C.at[day, t]) else p["peak"]
        equity = cash + sum(p["value"] for p in pos.values())
        curve.append((day, equity))
        # 3. Decide (on Fridays; trades happen at next open).
        if mode == "fixed":
            if day not in month_ends:
                continue
            ok = rank.loc[day].dropna()
            top = list(ok.sort_values(ascending=False).index[:n_pos])
            if market_filter and not spy_ok.at[day]:
                top = []
            pending = ([t for t in pos if t not in top], [t for t in top if t not in pos])
            continue
        if day not in fridays:
            continue
        sells = []
        for t, p in pos.items():
            c = C.at[day, t]
            if pd.isna(c) or c < sma_exit.at[day, t] or c < p["peak"] * (1 - trail) \
                    or rank.at[day, t] < keep_pct:
                sells.append(t)
        free = n_pos - len(pos) + len(sells)
        buys = []
        if free > 0 and (spy_ok.at[day] or not market_filter):
            r = rank.loc[day]
            cand = r[(r >= entry_pct) & (S.loc[day] > sma200.loc[day])].sort_values(ascending=False)
            buys = [t for t in cand.index if t not in pos][:free]
        if sells or buys:
            pending = (sells, buys)
    return pd.Series(dict(curve)), pd.DataFrame(trades)


def equal_weight(C) -> pd.Series:
    """Equal weight of every stock that was in the index that day, rebalanced daily, no costs.
    Shares the remaining bias (stocks later removed are missing), so it's the fair yardstick."""
    S = C.drop(columns=["SPY", "SHY"])
    r = S.pct_change().where(membership(S.index, S.columns).shift(1, fill_value=False))
    return (1 + r.loc[START:].mean(axis=1).fillna(0)).cumprod()


def metrics(eq: pd.Series, cash: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    rf = cash.pct_change().reindex(r.index).fillna(0)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"end": 100 * eq.iloc[-1] / eq.iloc[0], "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
            "vol": r.std() * np.sqrt(252), "sharpe": (r - rf).mean() / (r - rf).std() * np.sqrt(252),
            "dd": (eq / eq.cummax() - 1).min()}


def main():
    C, O = load_matrix()
    print(f"{C.shape[1] - 2} stocks, results {START:%Y-%m-%d} -> {C.index[-1]:%Y-%m-%d}")
    spy = (C["SPY"].loc[START:] / C["SPY"].loc[START:].iloc[0])
    cash = C["SHY"].loc[START:]
    curves = {"S&P 500 (SPY)": spy, "Equal-weight index members": equal_weight(C)}
    trade_logs = {}
    variants = {
        "Momentum top 10, fixed monthly": dict(mode="fixed"),
        "Momentum top 10, follow the trend": dict(mode="dynamic"),
        "  + market filter": dict(mode="dynamic", market_filter=True),
        "  + market filter, 20 stocks": dict(mode="dynamic", market_filter=True, n_pos=20),
    }
    for name, kw in variants.items():
        print(f"  simulating: {name.strip()}")
        curves[name], trade_logs[name] = simulate(C, O, **kw)

    print(f"\n{'model':38} {'€100 ->':>8} {'per yr':>7} {'vol':>6} {'Sharpe':>7} {'max DD':>7} "
          f"{'trades/yr':>9} {'avg hold':>8}")
    yrs = (spy.index[-1] - spy.index[0]).days / 365.25
    for name, eq in curves.items():
        m = metrics(eq, cash)
        t = trade_logs.get(name)
        extra = (f"{len(t) / yrs:9.0f} {(t['exit'] - t['entry']).dt.days.mean():7.0f}d"
                 if t is not None and len(t) else f"{'':9} {'':8}")
        print(f"{name:38} {m['end']:8.0f} {m['cagr']:+7.1%} {m['vol']:6.1%} {m['sharpe']:7.2f} "
              f"{m['dd']:7.1%} {extra}")

    names = list(curves)
    short = ["SPY", "EqualW", "Fixed", "Trend", "+Filter", "+F 20stk"]
    print(f"\nBy period: {'':16}" + "".join(f"{s:>10}" for s in short))
    for label, lo, hi in PERIODS + [("TRAIN (2013-2018)", "2013-01-01", "2018-12-31"),
                                    ("TEST (2019-now)", "2019-01-01", "2026-12-31")]:
        row = []
        for n in names:
            seg = curves[n].loc[lo:hi]
            row.append(seg.iloc[-1] / seg.iloc[0] - 1 if len(seg) > 1 else np.nan)
        print(f"  {label:25}" + "".join(f"{v:+10.0%}" for v in row))

    for name, t in trade_logs.items():
        if len(t):
            w = t["ret"]
            print(f"\n{name.strip()}: {len(t)} closed trades, win rate {(w > 0).mean():.0%}, "
                  f"avg win {w[w > 0].mean():+.1%}, avg loss {w[w <= 0].mean():+.1%}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for n, eq in curves.items():
            ax.plot(eq.index, 100 * eq / eq.iloc[0], label=n.strip(),
                    lw=2.2 if n.startswith("S&P") else 1.3, color="black" if n.startswith("S&P") else None)
        ax.set_yscale("log"); ax.set_ylabel("€ (log scale)"); ax.legend(fontsize=8)
        ax.set_title("Follow-the-trend stock models vs S&P 500, after costs")
        plt.tight_layout(); plt.savefig(config.DATA_DIR / "momentum.png", dpi=120)
        print("\nChart saved to data/momentum.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
