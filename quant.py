"""Simple monthly ETF strategies vs the S&P 500, 2006 - today.

    python quant.py

All rules and settings are taken from the original publications, not tuned
here, so every year after publication is a genuine out-of-sample test.

No look-ahead: the decision uses closing prices on the last trading day of a
month, and the switch happens at the NEXT day's close. Prices are total-return
(dividends reinvested, from Yahoo's adjusted prices). Each switch costs
COST_PER_SWITCH of the portfolio.
"""
import numpy as np
import pandas as pd

import backtest as bt
import config

START = pd.Timestamp("2004-01-01")      # data start; 12 months of lookback before results
RESULTS_FROM = pd.Timestamp("2006-01-01")
COST_PER_SWITCH = 0.002                 # 0.1% sell + 0.1% buy (spread/slippage; T212 has no commission)

UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "VNQ", "SHY", "AGG"]
MOMENTUM_ASSETS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "VNQ"]
CASH = "SHY"   # 1-3 year US Treasuries, the closest long-history stand-in for cash
BONDS = "AGG"  # US aggregate bond index, as in Antonacci (2014)

PERIODS = [  # market regimes, fixed by calendar
    ("2006-07 pre-crisis", "2006-01-01", "2007-06-30"),
    ("2007-09 financial crisis", "2007-07-01", "2009-03-09"),
    ("2009-19 bull market", "2009-03-10", "2019-12-31"),
    ("2020 covid", "2020-01-01", "2020-12-31"),
    ("2021", "2021-01-01", "2021-12-31"),
    ("2022 bear market", "2022-01-01", "2022-12-31"),
    ("2023-26 recent", "2023-01-01", "2026-12-31"),
]


# ---- Strategies: each gets month-end closes up to the decision date and returns weights ----

def buy_hold(px: pd.DataFrame, daily: pd.DataFrame) -> dict:
    return {"SPY": 1.0}


def buy_hold_qqq(px, daily):
    return {"QQQ": 1.0}


def trend_spy(px, daily):
    """Faber (2007): S&P 500 when above its 10-month (~200-day) moving average, else cash (T-bills)."""
    return {"SPY": 1.0} if daily["SPY"].iloc[-1] > daily["SPY"].iloc[-200:].mean() else {CASH: 1.0}


def trend_qqq(px, daily):
    """Same trend rule applied to the Nasdaq-100."""
    return {"QQQ": 1.0} if daily["QQQ"].iloc[-1] > daily["QQQ"].iloc[-200:].mean() else {CASH: 1.0}


def dual_momentum(px, daily):
    """Antonacci (2014) Global Equities Momentum: 12-month returns.
    If US stocks beat cash, hold the stronger of US / international stocks, else bonds."""
    r = px.iloc[-1] / px.iloc[-13] - 1
    if r["SPY"] <= r[CASH]:
        return {BONDS: 1.0}
    return {"SPY": 1.0} if r["SPY"] >= r["EFA"] else {"EFA": 1.0}


def multi_asset_momentum(px, daily, top: int = 3):
    """Faber (2010) / Keller-style relative strength: average of 3, 6 and 12-month returns.
    Hold the top 3 equally; any of them weaker than cash is replaced by cash."""
    assets = MOMENTUM_ASSETS
    score = sum(px[assets].iloc[-1] / px[assets].iloc[-1 - m] - 1 for m in (3, 6, 12)) / 3
    cash_score = sum(px[CASH].iloc[-1] / px[CASH].iloc[-1 - m] - 1 for m in (3, 6, 12)) / 3
    w = {}
    for a in score.sort_values(ascending=False).index[:top]:
        key = a if score[a] > cash_score else CASH
        w[key] = w.get(key, 0) + 1 / top
    return w


STRATEGIES = {
    "S&P 500 buy & hold (benchmark)": buy_hold,
    "Trend filter on S&P 500": trend_spy,
    "Nasdaq-100 buy & hold": buy_hold_qqq,
    "Trend filter on Nasdaq-100": trend_qqq,
    "Dual momentum (US/intl/bonds)": dual_momentum,
    "Multi-asset momentum (top 3 of 9)": multi_asset_momentum,
}


def load() -> pd.DataFrame:
    prices = bt.load_prices(UNIVERSE, START, pd.Timestamp.now() + pd.Timedelta(days=1))
    missing = set(UNIVERSE) - set(prices)
    if missing:
        raise SystemExit(f"No prices for {missing} (Yahoo rate limit?). Rerun in a few minutes.")
    return pd.DataFrame({t: prices[t]["Close"] for t in UNIVERSE}).dropna()


def run(strategy, close: pd.DataFrame) -> tuple[pd.Series, int]:
    """Daily equity curve (starts at 1.0) and number of months with a switch."""
    rets = close.pct_change().fillna(0.0)
    month_ends = close.groupby(close.index.to_period("M")).tail(1).index
    month_ends = month_ends[month_ends >= RESULTS_FROM - pd.Timedelta(days=40)]
    weights, schedule = {}, {}
    switches = 0
    for d in month_ends:
        hist = close.loc[:d]
        monthly = hist.groupby(hist.index.to_period("M")).tail(1)
        new = strategy(monthly, hist)
        nxt = close.index.searchsorted(d) + 1
        if nxt < len(close):
            schedule[close.index[nxt]] = new  # trade at next day's close
    eq, cur, out = 1.0, {}, []
    for day in close.index[close.index >= RESULTS_FROM]:
        eq *= 1 + sum(w * rets.at[day, a] for a, w in cur.items())
        if day in schedule:
            new = schedule[day]
            turnover = sum(abs(new.get(a, 0) - cur.get(a, 0)) for a in set(new) | set(cur)) / 2
            if turnover > 1e-9:
                eq *= 1 - COST_PER_SWITCH * turnover
                switches += 1
            cur = new
        out.append((day, eq))
    s = pd.Series(dict(out))
    return s, switches


def metrics(eq: pd.Series, cash: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    rf = cash.pct_change().reindex(r.index).fillna(0)
    return {
        "per_year": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
        "volatility": r.std() * np.sqrt(252),
        "sharpe": (r - rf).mean() / (r - rf).std() * np.sqrt(252),
        "max_drawdown": (eq / eq.cummax() - 1).min(),
        "€100 becomes": 100 * eq.iloc[-1] / eq.iloc[0],
    }


def main():
    close = load()
    cash_curve = close[CASH][close.index >= RESULTS_FROM]
    curves, switches = {}, {}
    for name, f in STRATEGIES.items():
        curves[name], switches[name] = run(f, close)
    bench = curves["S&P 500 buy & hold (benchmark)"]
    years = (bench.index[-1] - bench.index[0]).days / 365.25

    print(f"Results {bench.index[0]:%Y-%m-%d} -> {bench.index[-1]:%Y-%m-%d}, after costs\n")
    print(f"{'strategy':36} {'€100 ->':>8} {'per yr':>7} {'vol':>6} {'Sharpe':>7} {'max DD':>7} "
          f"{'trades/yr':>9} {'12m beats':>9}")
    roll_b = bench.pct_change(252)
    for name, eq in curves.items():
        m = metrics(eq, cash_curve)
        beats = (eq.pct_change(252) > roll_b).loc[roll_b.notna()].mean()
        print(f"{name:36} {m['€100 becomes']:8.0f} {m['per_year']:+7.1%} {m['volatility']:6.1%} "
              f"{m['sharpe']:7.2f} {m['max_drawdown']:7.1%} {switches[name] / years:9.1f} "
              f"{'-' if eq is bench else f'{beats:.0%}':>9}")
    print("12m beats = share of all rolling 12-month windows in which the strategy beat the S&P 500")

    print(f"\nReturn by market period (S&P 500 first)")
    names = list(curves)
    print(f"  {'period':26}" + "".join(f"{n.split('(')[0][:16]:>18}" for n in names))
    for label, lo, hi in PERIODS:
        row = []
        for n in names:
            seg = curves[n].loc[lo:hi]
            row.append(seg.iloc[-1] / seg.iloc[0] - 1 if len(seg) > 1 else np.nan)
        print(f"  {label:26}" + "".join(f"{v:+18.1%}" for v in row))

    print(f"\nCalendar years")
    print(f"  {'year':6}" + "".join(f"{n.split('(')[0][:16]:>18}" for n in names))
    for y in range(RESULTS_FROM.year, bench.index[-1].year + 1):
        row = [curves[n].loc[str(y)] for n in names]
        print(f"  {y:<6}" + "".join(f"{s.iloc[-1] / s.iloc[0] - 1:+18.1%}" if len(s) > 1 else f"{'':18}"
                                     for s in row))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for n, eq in curves.items():
            ax.plot(eq.index, 100 * eq / eq.iloc[0], label=n, lw=2.2 if eq is bench else 1.3,
                    color="black" if eq is bench else None)
        ax.set_yscale("log"); ax.set_ylabel("€ (log scale)"); ax.legend(fontsize=8)
        ax.set_title("€100 invested in 2006, after costs")
        plt.tight_layout(); plt.savefig(config.DATA_DIR / "quant_strategies.png", dpi=120)
        print("\nChart saved to data/quant_strategies.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
