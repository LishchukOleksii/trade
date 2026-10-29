"""Robustness of the weekly strategies: position weights, portfolio size, entry time.

    python ml_robust.py

Same weekly walk-forward predictions as ml_short_costs.py (2015-2026). All
settings were fixed before the first run:

    weighting  equal       1/N each (what we used so far)
               inv_vol     proportional to 1 / (daily volatility over 63 days),
                           so calm stocks get more money than wild ones
               score       linear in the model's ranking: the top pick gets
                           1.5x the equal weight, the last pick 0.5x
    size       10, 20, 30 stocks; sell a holding only when it leaves the top 100
    entry      Monday open or Monday close (Friday's signal is only known after
               Friday's close); exit at the following Friday's close
Costs are charged on every change in weights (including reweighting), at full
cost (0.25%: FX fee + slippage) and with a USD balance (0.10%). The S&P 500 is
measured over exactly the same days.

Known bias as before: stocks later removed from the index are missing.
"""
import numpy as np
import pandas as pd

import config
import ml_model as mm
from momentum import COST

USD_COST = 0.0010
BUFFER = 100
SIZES = [10, 20, 30]
WEIGHTINGS = ["equal", "inv_vol", "score"]
CACHE = config.DATA_DIR / "ml" / "weekly_preds.csv"


def weekly_predictions(C, V, sector) -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["date"])
    df = mm.build_dataset(C, V, sector, period="W")
    full = mm.models
    mm.models = lambda: {k: v for k, v in full().items() if k != "nn"}
    preds = mm.walk_forward(df, verbose=False)
    mm.models = full
    preds["reversal"] = -df.loc[preds.index, "mom_1m"]
    CACHE.parent.mkdir(exist_ok=True)
    preds.to_csv(CACHE, index=False)
    return preds


def load_open(columns) -> pd.DataFrame:
    out = {}
    for t in columns:
        f = config.DATA_DIR / "prices" / f"{t}.csv"
        if f.exists():
            out[t] = pd.read_csv(f, index_col=0, parse_dates=True)["Open"]
    return pd.DataFrame(out)


def weights_for(names: list[str], weighting: str, vol: pd.Series) -> dict:
    n = len(names)
    if weighting == "equal":
        raw = np.ones(n)
    elif weighting == "inv_vol":
        v = vol.reindex(names)
        raw = 1 / v.fillna(v.median()).clip(lower=1e-4).values
    else:  # score: names are ordered best first
        raw = 1.5 - np.arange(n) / max(n - 1, 1)
    return dict(zip(names, raw / raw.sum()))


def trade(p: pd.DataFrame, col: str, n: int, weighting: str, vol: pd.DataFrame) -> pd.DataFrame:
    held, prev_w, rows = [], {}, []
    for d, g in p.groupby("date"):
        ranked = g.sort_values(col, ascending=False)["ticker"].tolist()
        rank = {t: i for i, t in enumerate(ranked)}
        keep = [t for t in held if rank.get(t, 10**9) < BUFFER]
        new = [t for t in ranked if t not in keep][: n - len(keep)]
        now = sorted(keep + new, key=rank.get)
        w = weights_for(now, weighting, vol.loc[d] if d in vol.index else pd.Series(dtype=float))
        fwd = g.set_index("ticker")["fwd_ret"]
        r = sum(wt * fwd[t] for t, wt in w.items())
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(w) | set(prev_w))
        rows.append({"date": d, "gross": r, "turnover": turnover})
        held, prev_w = now, w
    return pd.DataFrame(rows).set_index("date")


def main():
    C, V, sector = mm.load()
    print("Weekly walk-forward predictions (cached after the first run)...")
    preds = weekly_predictions(C, V, sector)
    wk = pd.DatetimeIndex(sorted(preds["date"].unique()))
    days = C.index
    nxt = [days[i + 1] if (i := days.searchsorted(w)) + 1 < len(days) else pd.NaT for w in wk]
    S = C.drop(columns=["SPY", "SHY"])
    O = load_open(list(S.columns) + ["SPY"]).reindex(days)
    vol = S.pct_change(fill_method=None).rolling(63).std().reindex(wk)

    print(f"\n{'entry':7}{'model':10}{'size':>5}{'weights':>9}{'full cost':>11}{'USD cost':>10}{'Sharpe':>8}"
          f"{'max DD':>8}{'2015-20':>9}{'2021-26':>9}")
    rows = []
    for entry in ["open", "close"]:
        entry_px = (O if entry == "open" else C).reindex(nxt).set_axis(wk)
        fwd = (S.reindex(wk).shift(-1) / entry_px[S.columns] - 1).stack(future_stack=True)
        fwd.index.names = ["date", "ticker"]
        p = preds.drop(columns="fwd_ret").set_index(["date", "ticker"]).join(fwd.rename("fwd_ret"))
        p = p.reset_index().dropna(subset=["fwd_ret"])
        spy = (C["SPY"].reindex(wk).shift(-1) / entry_px["SPY"] - 1).dropna()
        shy = (C["SHY"].reindex(wk).shift(-1) / C["SHY"].reindex(nxt).set_axis(wk) - 1).reindex(spy.index)

        def stats(r):
            r = r.reindex(spy.index).dropna()
            eq = (1 + r).cumprod()
            ex = r - shy.reindex(r.index)
            return ((eq.iloc[-1]) ** (52 / len(r)) - 1, ex.mean() / ex.std() * np.sqrt(52),
                    (eq / eq.cummax() - 1).min(), (1 + r.loc["2015":"2020"]).prod() - 1,
                    (1 + r.loc["2021":"2026"]).prod() - 1)

        s = stats(spy)
        print(f"{entry:7}{'S&P 500':10}{'':>5}{'':>9}{'':>11}{s[0]:+10.1%}{s[1]:8.2f}{s[2]:8.1%}{s[3]:+9.0%}{s[4]:+9.0%}")
        for model in ["reversal", "gbrt"]:
            for n in SIZES:
                for wgt in WEIGHTINGS:
                    t = trade(p, model, n, wgt, vol)
                    full = stats(t["gross"] - COST * t["turnover"])[0]
                    cagr, sh, dd, h1, h2 = stats(t["gross"] - USD_COST * t["turnover"])
                    rows.append({"entry": entry, "model": model, "size": n, "weights": wgt, "full_cost": full,
                                 "usd_cost": cagr, "sharpe": sh, "max_dd": dd, "h1": h1, "h2": h2,
                                 "spy": s[0], "spy_h1": s[3], "spy_h2": s[4]})
                    print(f"{entry:7}{model:10}{n:5}{wgt:>9}{full:+11.1%}{cagr:+10.1%}{sh:8.2f}{dd:8.1%}"
                          f"{h1:+9.0%}{h2:+9.0%}")
        print()
    pd.DataFrame(rows).to_csv(config.DATA_DIR / "ml" / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
