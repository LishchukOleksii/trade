"""Short-term version: does predicting NEXT WEEK work better than next month?

    python ml_short.py

Same price/volume features and walk-forward test as ml_model.py, but decisions
every Friday close and the target is the following week's return. Shown
before and after costs: each euro traded costs COST (0.15% FX fee + 0.10%
slippage), so a full swap of the portfolio costs about 0.5%.
Models: momentum and 1-month reversal (no learning), ridge, boosted trees
(the neural net is skipped here: 5x more rows, and it was not better monthly).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import ml_model as mm
from momentum import COST


def main():
    C, V, sector = mm.load()
    print("Building weekly dataset...")
    df = mm.build_dataset(C, V, sector, period="W")
    print(f"{len(df)} stock-weeks")
    full = mm.models
    mm.models = lambda: {k: v for k, v in full().items() if k != "nn"}
    preds = mm.walk_forward(df, verbose=False)
    preds["reversal"] = -df.loc[preds.index, "mom_1m"]     # buy last month's losers

    p = preds.dropna(subset=["fwd_ret"])
    weeks = sorted(p["date"].unique())
    spy_w = C["SPY"].reindex(weeks)
    spy_ret = (spy_w.shift(-1) / spy_w - 1).dropna()
    yrs = len(spy_ret) / 52
    print(f"\nWeekly, {spy_ret.index[0]:%Y-%m} -> {spy_ret.index[-1]:%Y-%m}; "
          f"S&P 500 {(1 + spy_ret).prod() ** (1 / yrs) - 1:+.1%}/yr")
    print(f"{'model':10}{'rank IC':>9}{'t':>6}{'turnover/wk':>13}{'top10 before costs':>20}{'after costs':>13}"
          f"{'top50 before':>14}{'after':>8}")
    for m in ["momentum", "reversal", "ridge", "gbrt"]:
        ic = p.groupby("date").apply(lambda g: spearmanr(g[m], g["fwd_ret"]).statistic)
        line = f"{m:10}{ic.mean():+9.3f}{ic.mean() / ic.std() * np.sqrt(len(ic)):6.1f}"
        for n in (10, 50):
            gross, net, prev, turns = [], [], set(), []
            for d, g in p.groupby("date"):
                top = set(g.nlargest(n, m)["ticker"])
                turnover = len(top - prev) / n * 2 if prev else 1.0
                r = g[g["ticker"].isin(top)]["fwd_ret"].mean()
                gross.append(r); net.append(r - COST * turnover); turns.append(turnover / 2)
                prev = top
            ann = lambda x: (1 + pd.Series(x)).prod() ** (1 / yrs) - 1
            if n == 10:
                line += f"{np.mean(turns):13.0%}"
            line += f"{ann(gross):+20.1%}{ann(net):+13.1%}" if n == 10 else f"{ann(gross):+14.1%}{ann(net):+8.1%}"
        print(line)


if __name__ == "__main__":
    main()
