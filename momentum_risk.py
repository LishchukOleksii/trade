"""Does professional-style risk control improve the momentum strategy?

    python momentum_risk.py

Compares, on the same point-in-time S&P 500 data as momentum.py:
    A  top-10 momentum, equal weight                  (baseline)
    B  A + sector cap: at most SECTOR_CAP stocks per GICS sector
    C  A + volatility scaling (Barroso & Santa-Clara 2015)
    D  A + both

Settings were fixed BEFORE the first run and are not tuned:
    SECTOR_CAP = 3        a common rule of thumb in risk models
    VOL_TARGET = 15%      a bit below the S&P 500's long-run volatility
    VOL_LOOKBACK = 126    trading days (6 months), as in Barroso & Santa-Clara
    exposure capped at 100% (no leverage, as on a Trading 212 Invest account);
    the unused part sits in short-term Treasuries (SHY)

Mechanics: month-end decision, all positions reset to target weights (so
every variant uses the same engine), trades at the next day's close, costs on
every euro traded. Known bias as in momentum.py: stocks later removed from the
index are missing, so compare the variants with each other first.
"""
import numpy as np
import pandas as pd

import config
from momentum import COST, START, load_matrix, membership

SECTOR_CAP = 3
VOL_TARGET = 0.15
VOL_LOOKBACK = 126
N_POS = 10
SPLIT = "2019-01-01"


def pick(rank_row: pd.Series, sector: dict, cap: int | None) -> list[str]:
    chosen, per_sector = [], {}
    for t in rank_row.dropna().sort_values(ascending=False).index:
        s = sector.get(t, "?")
        if cap and per_sector.get(s, 0) >= cap:
            continue
        chosen.append(t)
        per_sector[s] = per_sector.get(s, 0) + 1
        if len(chosen) == N_POS:
            break
    return chosen


def simulate(C: pd.DataFrame, sector_cap=None, vol_target=None) -> tuple[pd.Series, pd.Series]:
    """Returns (equity curve, exposure to stocks over time)."""
    stocks = [c for c in C.columns if c not in ("SPY", "SHY")]
    S = C[stocks]
    mom = (S.shift(21) / S.shift(252) - 1).where(membership(S.index, stocks))
    rets = C.pct_change().fillna(0.0)
    sp = pd.read_csv(config.DATA_DIR / "sp500.csv")
    sector = dict(zip(sp["Symbol"].str.replace(".", "-", regex=False), sp["GICS Sector"]))

    days = C.index[C.index >= START]
    month_ends = set(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    w = {"SHY": 1.0}       # current weights (drift daily)
    pending = None
    equity, curve, expo = 1.0, [], []
    for k, day in enumerate(days):
        # Daily return with drifting weights.
        r = sum(wt * rets.at[day, a] for a, wt in w.items())
        equity *= 1 + r
        w = {a: wt * (1 + rets.at[day, a]) / (1 + r) for a, wt in w.items()}
        # Trade decided yesterday, executed at today's close.
        if pending is not None:
            turnover = sum(abs(pending.get(a, 0) - w.get(a, 0)) for a in set(pending) | set(w))
            equity *= 1 - COST * turnover
            w, pending = pending, None
        curve.append((day, equity))
        expo.append((day, 1 - w.get("SHY", 0)))
        if day not in month_ends:
            continue
        top = pick(mom.loc[day], sector, sector_cap)
        if not top:
            continue
        scale = 1.0
        if vol_target:
            hist = S[top].loc[:day].iloc[-VOL_LOOKBACK:].pct_change().mean(axis=1)
            vol = hist.std() * np.sqrt(252)
            scale = min(1.0, vol_target / vol) if vol > 0 else 1.0
        pending = {t: scale / len(top) for t in top}
        if scale < 1:
            pending["SHY"] = 1 - scale
    return pd.Series(dict(curve)), pd.Series(dict(expo))


def stats(eq: pd.Series, shy: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    rf = shy.pct_change().reindex(r.index).fillna(0)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    seg = lambda a, b: eq.loc[a:b].iloc[-1] / eq.loc[a:b].iloc[0] - 1
    return {"cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1, "vol": r.std() * np.sqrt(252),
            "sharpe": (r - rf).mean() / (r - rf).std() * np.sqrt(252), "dd": (eq / eq.cummax() - 1).min(),
            "train": seg(str(START.date()), "2018-12-31"), "test": seg(SPLIT, "2026-12-31"),
            "covid": seg("2020-02-19", "2020-03-23"), "y2022": seg("2022-01-01", "2022-12-31")}


def main():
    C, _ = load_matrix()
    shy = C["SHY"].loc[START:]
    spy = C["SPY"].loc[START:] / C["SPY"].loc[START:].iloc[0]
    curves = {"S&P 500": (spy, None)}
    variants = {"A  top 10 (baseline)": {}, "B  + sector cap 3": {"sector_cap": SECTOR_CAP},
                "C  + vol scaling 15%": {"vol_target": VOL_TARGET},
                "D  + both": {"sector_cap": SECTOR_CAP, "vol_target": VOL_TARGET}}
    for name, kw in variants.items():
        curves[name] = simulate(C, **kw)

    print(f"Results {START:%Y-%m-%d} -> {C.index[-1]:%Y-%m-%d}, after costs, local data\n")
    print(f"{'':24}{'per yr':>8}{'vol':>7}{'Sharpe':>8}{'max DD':>8}{'2013-18':>9}{'2019-26':>9}"
          f"{'covid':>8}{'2022':>7}{'avg expo':>9}")
    for name, (eq, ex) in curves.items():
        s = stats(eq, shy)
        print(f"{name:24}{s['cagr']:+8.1%}{s['vol']:7.1%}{s['sharpe']:8.2f}{s['dd']:8.1%}{s['train']:+9.0%}"
              f"{s['test']:+9.0%}{s['covid']:+8.0%}{s['y2022']:+7.0%}"
              f"{'' if ex is None else f'{ex.mean():9.0%}'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for name, (eq, _) in curves.items():
            ax.plot(eq.index, 1000 * eq / eq.iloc[0], label=name,
                    lw=2.2 if name == "S&P 500" else 1.3, color="black" if name == "S&P 500" else None)
        ax.set_yscale("log"); ax.set_ylabel("€ (log scale)"); ax.legend(fontsize=8)
        ax.set_title("Momentum with professional-style risk controls vs S&P 500")
        plt.tight_layout(); plt.savefig(config.DATA_DIR / "momentum_risk.png", dpi=120)
        print("\nChart saved to data/momentum_risk.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
