"""Adapting the strategy to market risk (regime switching).

    python momentum_regime.py

Two momentum versions from momentum_plus.py: "plain" (aggressive, highest
return) and "residual + quality" (defensive, steadier). Can switching between
them by market risk beat simply holding a fixed mix of both?

Rules fixed before the first run. Decisions at each month end, using only
data up to that day; everything else as in momentum_plus.py (monthly, top-10
equal weight per sleeve, costs, survivor-only data 2013-2026).

    static plain          plain momentum always
    static resid+qual     residual + quality always
    fixed 50/50           half in each, every month (the benchmark for switching)
    switch on volatility  S&P 500 63-day volatility above its median of the previous
                          756 trading days -> resid+qual, otherwise plain
    switch on trend       S&P 500 below its 200-day average -> resid+qual, otherwise plain
    size by volatility    plain momentum, 10 stocks when calm, 30 when volatile
"""
import numpy as np
import pandas as pd

import config
import momentum_plus as mp
from momentum import COST, START, load_matrix


def simulate(C: pd.DataFrame, weights_for) -> pd.Series:
    """weights_for(date) -> {ticker: weight}. Monthly, costs on every change in weights."""
    rets = C.pct_change(fill_method=None).fillna(0.0)
    days = C.index[C.index >= START]
    month_ends = set(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    w, pending, equity, curve = {"SHY": 1.0}, None, 1.0, []
    for day in days:
        r = sum(wt * rets.at[day, a] for a, wt in w.items())
        equity *= 1 + r
        w = {a: wt * (1 + rets.at[day, a]) / (1 + r) for a, wt in w.items()}
        if pending is not None:
            turnover = sum(abs(pending.get(a, 0) - w.get(a, 0)) for a in set(pending) | set(w))
            equity *= 1 - COST * turnover
            w, pending = pending, None
        curve.append((day, equity))
        if day in month_ends:
            target = weights_for(day)
            if target:
                pending = target
    return pd.Series(dict(curve))


def main():
    C, _ = load_matrix()
    sc = mp.scores(C)
    days = C.index[C.index >= START]
    month_ends = sorted(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    print("loading quality data (SEC)...")
    quality = mp.quality_panel(C, month_ends)

    spy = C["SPY"]
    vol63 = spy.pct_change().rolling(63).std() * np.sqrt(252)
    volatile = vol63 > vol63.rolling(756).median()
    downtrend = spy < spy.rolling(200).mean()

    def top(score: pd.Series, n=10) -> list[str]:
        return list(score.dropna().sort_values(ascending=False).index[:n])

    def plain(d, n=10):
        return top(sc["plain"].loc[d], n)

    def resid_qual(d):
        if d not in quality.index:
            return top(sc["residual"].loc[d])
        return top((sc["residual"].loc[d].rank(pct=True) + quality.loc[d].rank(pct=True)) / 2)

    def equal(names, total=1.0):
        return {t: total / len(names) for t in names}

    def mix(a, b):
        out = equal(a, 0.5)
        for t, w in equal(b, 0.5).items():
            out[t] = out.get(t, 0) + w
        return out

    rules = {
        "static plain": lambda d: equal(plain(d)),
        "static resid+qual": lambda d: equal(resid_qual(d)),
        "fixed 50/50": lambda d: mix(plain(d), resid_qual(d)),
        "switch on volatility": lambda d: equal(resid_qual(d) if volatile.loc[d] else plain(d)),
        "switch on trend": lambda d: equal(resid_qual(d) if downtrend.loc[d] else plain(d)),
        "size by volatility": lambda d: equal(plain(d, 30 if volatile.loc[d] else 10)),
    }

    me = pd.DatetimeIndex(month_ends)
    print(f"Volatile regime in {volatile.reindex(me).mean():.0%} of months, "
          f"downtrend in {downtrend.reindex(me).mean():.0%}")

    shy = C["SHY"].loc[START:]
    idx = C["SPY"].loc[START:] / C["SPY"].loc[START:].iloc[0]
    rows, curves = {"S&P 500": mp.stats(idx, shy)}, {"S&P 500": idx}
    for name, rule in rules.items():
        print(f"simulating {name}...")
        curves[name] = simulate(C, rule)
        rows[name] = mp.stats(curves[name], shy)

    print(f"\nMonthly, after costs, {START:%Y-%m} -> {C.index[-1]:%Y-%m} (survivor-only data)\n")
    print(f"{'':22}{'per yr':>8}{'vol':>7}{'Sharpe':>8}{'max DD':>8}{'2013-18':>9}{'2019-26':>9}{'2022':>7}{'covid':>7}")
    for name, s in rows.items():
        print(f"{name:22}{s['cagr']:+8.1%}{s['vol']:7.1%}{s['sharpe']:8.2f}{s['dd']:8.1%}{s['h1']:+9.0%}"
              f"{s['h2']:+9.0%}{s['y2022']:+7.0%}{s['covid']:+7.0%}")
    pd.DataFrame(rows).T.to_csv(config.DATA_DIR / "momentum_regime_stats.csv")


if __name__ == "__main__":
    main()
