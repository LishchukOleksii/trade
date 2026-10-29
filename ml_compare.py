"""Which data actually helps the ML models? Same walk-forward test, different inputs.

    python ml_compare.py

Feature sets:
    price         the 13 price/volume/market features of ml_model.py
    + analyst     price + analyst rating and price-target features
    + insider     price + insider purchase features
    + fundamental price + profitability, asset growth, leverage (SEC filings)
    all           everything
Model settings, test years and costs are identical to ml_model.py.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
import ml_features as mf
import ml_model as mm
from momentum import COST

SETS = {
    "price": [],
    "+ analyst": mf.GROUPS["analyst"],
    "+ insider": mf.GROUPS["insider"],
    "+ fundamental": mf.GROUPS["fundamental"],
    "all": sum(mf.GROUPS.values(), []),
}


def scores(preds: pd.DataFrame, col: str, spy_ret: pd.Series, shy_ret: pd.Series) -> dict:
    p = preds.dropna(subset=["fwd_ret"])
    ic = p.groupby("date").apply(lambda g: spearmanr(g[col], g["fwd_ret"]).statistic)
    out = {"IC": ic.mean(), "t": ic.mean() / ic.std() * np.sqrt(len(ic))}
    for n in (10, 50):
        rets, prev = [], set()
        for d, g in p.groupby("date"):
            top = set(g.nlargest(n, col)["ticker"])
            turnover = len(top - prev) / n * 2 if prev else 1.0
            rets.append((d, g[g["ticker"].isin(top)]["fwd_ret"].mean() - COST * turnover))
            prev = top
        r = pd.Series(dict(rets)).reindex(spy_ret.index).dropna()
        ex = r - shy_ret.reindex(r.index)
        out[f"top{n}"] = (1 + r).prod() ** (12 / len(r)) - 1
        out[f"sharpe{n}"] = ex.mean() / ex.std() * np.sqrt(12)
    return out


def main():
    C, V, sector = mm.load()
    days = C.index
    month_ends = pd.Series(days, index=days).groupby(days.to_period("M")).max().values
    tickers = [c for c in C.columns if c not in ("SPY", "SHY")]
    print("Building features...")
    extra = mf.all_features(month_ends, tickers)
    df = mm.build_dataset(C, V, sector, extra)
    print(f"{len(df)} stock-months, {len(mm.STOCK_FEATURES) + len(mm.MARKET_FEATURES) + len(extra)} features\n")

    me = sorted(df.loc[df["date"].dt.year >= mm.FIRST_TEST_YEAR, "date"].unique())
    spy_m, shy_m = C["SPY"].reindex(me), C["SHY"].reindex(me)
    spy_ret = (spy_m.shift(-1) / spy_m - 1).dropna()
    shy_ret = (shy_m.shift(-1) / shy_m - 1).reindex(spy_ret.index)
    eq = (1 + spy_ret).cumprod()
    ex = spy_ret - shy_ret
    print(f"S&P 500 {spy_ret.index[0]:%Y-%m} -> {spy_ret.index[-1]:%Y-%m}: "
          f"{eq.iloc[-1] ** (12 / len(spy_ret)) - 1:+.1%}/yr, Sharpe {ex.mean() / ex.std() * np.sqrt(12):.2f}\n")

    rows, all_preds = [], {}
    base = mm.STOCK_FEATURES + mm.MARKET_FEATURES
    for set_name, add in SETS.items():
        print(f"training: {set_name}")
        preds = mm.walk_forward(df, base + add, verbose=False)
        all_preds[set_name] = preds
        models = ["momentum", "ridge", "gbrt", "nn"] if set_name == "price" else ["ridge", "gbrt", "nn"]
        for m in models:
            s = scores(preds, m, spy_ret, shy_ret)
            rows.append({"features": "(no learning)" if m == "momentum" else set_name, "model": m, **s})

    res = pd.DataFrame(rows)
    res.to_csv(config.DATA_DIR / "ml" / "comparison.csv", index=False)
    print(f"\n{'features':16}{'model':10}{'rank IC':>9}{'t':>6}{'top10/yr':>10}{'Sharpe':>8}{'top50/yr':>10}{'Sharpe':>8}")
    for r in res.itertuples():
        print(f"{r.features:16}{r.model:10}{r.IC:+9.3f}{r.t:6.1f}{r.top10:+10.1%}{r.sharpe10:8.2f}"
              f"{r.top50:+10.1%}{r.sharpe50:8.2f}")
    pd.concat({k: v.set_index(["date", "ticker"]) for k, v in all_preds.items()}, names=["set"]).to_csv(
        config.DATA_DIR / "ml" / "predictions_by_set.csv")


if __name__ == "__main__":
    main()
