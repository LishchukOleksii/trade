"""Can the weekly signal survive realistic costs? Two professional cost controls.

    python ml_short_costs.py

Same weekly walk-forward predictions as ml_short.py (2015-2026, never trained
on the test year). Two changes to how they are traded:

1. Cheaper trading: keep a USD balance in Trading 212, so US trades pay no
   0.15% currency fee; only slippage (0.10% per trade) remains.
       full cost:  0.25% per euro traded (FX fee + slippage)
       USD cost:   0.10% per euro traded
2. Turnover buffer: hold 10 stocks; each Friday sell a holding only if it has
   dropped out of the model's top K, then refill the free slots with the
   best-ranked stocks not yet held. K = 10 means no buffer.

Settings fixed before the first run: K = 50 is the main case; K = 25 and
K = 100 are shown as a robustness check, not chosen afterwards.
"""
import numpy as np
import pandas as pd

import ml_model as mm
from momentum import COST

USD_COST = 0.0010
N = 10
BUFFERS = [10, 25, 50, 100]


def trade(p: pd.DataFrame, col: str, k: int) -> pd.DataFrame:
    """Weekly holdings with a sell buffer. Returns gross return and turnover per week."""
    held, rows = [], []
    for d, g in p.groupby("date"):
        ranked = g.sort_values(col, ascending=False)["ticker"].tolist()
        rank = {t: i for i, t in enumerate(ranked)}
        keep = [t for t in held if rank.get(t, 10**9) < k]
        new = [t for t in ranked if t not in keep][: N - len(keep)]
        now = keep + new
        changed = (len(held) - len(keep)) + len(new) if held else N   # sells + buys
        r = g.set_index("ticker").loc[now, "fwd_ret"].mean()
        rows.append({"date": d, "gross": r, "turnover": changed / N})
        held = now
    return pd.DataFrame(rows).set_index("date")


def main():
    C, V, sector = mm.load()
    print("Building weekly dataset and walk-forward predictions...")
    df = mm.build_dataset(C, V, sector, period="W")
    full = mm.models
    mm.models = lambda: {k: v for k, v in full().items() if k != "nn"}
    preds = mm.walk_forward(df, verbose=False)
    preds["reversal"] = -df.loc[preds.index, "mom_1m"]
    for lag in (0, 1):
        report(C, preds, lag)


def report(C: pd.DataFrame, preds: pd.DataFrame, lag: int):
    """lag 0: trade at the Friday close the signal comes from (optimistic).
    lag 1: trade at the next trading day's close (what a bot can really do).
    Returns run from the entry close to the following Friday's close; the S&P 500
    is measured over exactly the same days."""
    wk = pd.DatetimeIndex(sorted(preds["date"].unique()))
    days = C.index
    entry_days = [days[i + lag] if (i := days.searchsorted(w)) + lag < len(days) else pd.NaT for w in wk]
    S = C.drop(columns=["SPY", "SHY"])
    fwd = (S.reindex(wk).shift(-1) / S.reindex(entry_days).set_axis(wk) - 1).stack(future_stack=True)
    fwd.index.names = ["date", "ticker"]
    p = preds.drop(columns="fwd_ret").set_index(["date", "ticker"]).join(fwd.rename("fwd_ret"))
    p = p.reset_index().dropna(subset=["fwd_ret"])
    period_ret = lambda s: (s.reindex(wk).shift(-1) / s.reindex(entry_days).set_axis(wk) - 1).dropna()
    spy, shy = period_ret(C["SPY"]), period_ret(C["SHY"])
    print(f"\n=== Entry at {'the signal Friday close' if lag == 0 else 'the next trading day close'} ===")

    def ann(r):
        r = r.reindex(spy.index).dropna()
        return (1 + r).prod() ** (52 / len(r)) - 1

    def sharpe(r):
        ex = (r - shy).reindex(spy.index).dropna()
        return ex.mean() / ex.std() * np.sqrt(52)

    def dd(r):
        eq = (1 + r.reindex(spy.index).dropna()).cumprod()
        return (eq / eq.cummax() - 1).min()

    half = lambda r, a, b: (1 + r.reindex(spy.index).loc[a:b]).prod() - 1
    print(f"{spy.index[0]:%Y-%m} -> {spy.index[-1]:%Y-%m}. S&P 500: {ann(spy):+.1%}/yr, "
          f"Sharpe {sharpe(spy):.2f}, max DD {dd(spy):.1%}, "
          f"2015-20 {half(spy, '2015', '2020'):+.0%}, 2021-26 {half(spy, '2021', '2026'):+.0%}\n")
    print(f"{'model':10}{'sell if not in top':>19}{'turnover/wk':>13}{'gross/yr':>10}{'full cost':>11}"
          f"{'USD cost':>10}{'Sharpe':>8}{'max DD':>8}{'2015-20':>9}{'2021-26':>9}")
    for m in ["gbrt", "reversal", "ridge", "momentum"]:
        for k in BUFFERS:
            t = trade(p, m, k)
            net_full = t["gross"] - COST * t["turnover"]
            net_usd = t["gross"] - USD_COST * t["turnover"]
            print(f"{m:10}{k:>19}{t['turnover'].mean():13.0%}{ann(t['gross']):+10.1%}{ann(net_full):+11.1%}"
                  f"{ann(net_usd):+10.1%}{sharpe(net_usd):8.2f}{dd(net_usd):8.1%}"
                  f"{half(net_usd, '2015', '2020'):+9.0%}{half(net_usd, '2021', '2026'):+9.0%}")
        print()


if __name__ == "__main__":
    main()
