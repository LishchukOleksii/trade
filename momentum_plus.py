"""Can momentum be improved? Five long-only variants from the literature.

    python momentum_plus.py

All variants: S&P 500 members point-in-time, decide at each month end, hold
the top 10 equally weighted (reset every month), trade at the next day's close,
costs on every euro traded, 2013-01 -> today. Same engine for all, so only the
ranking differs. Settings fixed before the first run.

    plain        return from 12 to 1 months ago (the live momentum bot)
    residual     Blitz, Huij & Martens (2011): the same window, but only the
                 part of each day's return NOT explained by the market (beta
                 from the same 12 months), divided by the volatility of those
                 residuals. Rewards beating the market steadily.
    high52       George & Hwang (2004): price relative to its 52-week high
    smooth       Da, Gurun & Warachka (2014) "frog in the pan": take the 50
                 strongest by plain momentum, keep the 10 whose rise was most
                 gradual (information discreteness: % of down days minus % of
                 up days, signed by the direction of the move; lower = smoother)
    mom+quality  AQR-style: average of the momentum rank and the gross
                 profitability rank (gross profit / assets, SEC filings, used 4
                 months after the year ends; ROA where gross profit is missing)
    resid+quality  residual momentum rank averaged with the quality rank

Known bias as before: stocks later removed from the index are missing, which
flatters all variants; compare them with each other, and verify the winner
on QuantConnect.
"""
import numpy as np
import pandas as pd

import config
import ml_features as mf
from momentum import COST, START, load_matrix, membership

N_POS = 10


def scores(C: pd.DataFrame) -> dict[str, pd.DataFrame]:
    stocks = [c for c in C.columns if c not in ("SPY", "SHY")]
    S = C[stocks]
    R = S.pct_change(fill_method=None)
    m = C["SPY"].pct_change()
    member = membership(S.index, stocks)

    plain = S.shift(21) / S.shift(252) - 1

    # Residual momentum over days t-252 .. t-21 (daily, beta from the same window).
    win = 231
    Rl, ml_ = R.shift(21), m.shift(21)
    cov = Rl.mul(ml_, axis=0).rolling(win).mean() - Rl.rolling(win).mean().mul(ml_.rolling(win).mean(), axis=0)
    beta = cov.div(ml_.rolling(win).var(ddof=0), axis=0)
    alpha_mean = Rl.rolling(win).mean() - beta.mul(ml_.rolling(win).mean(), axis=0)
    # residual = r - alpha - beta*m; its sum over the window = sum(r) - win*alpha - beta*sum(m) = 0 by OLS,
    # so use the residual return EXCLUDING the intercept (the market-adjusted part): sum(r - beta*m).
    resid_sum = Rl.rolling(win).sum() - beta.mul(ml_.rolling(win).sum(), axis=0)
    resid_var = (Rl.pow(2).rolling(win).mean() - Rl.rolling(win).mean() ** 2) - beta.pow(2).mul(ml_.rolling(win).var(ddof=0), axis=0)
    residual = resid_sum / np.sqrt(resid_var.clip(lower=1e-10) * win)
    del alpha_mean

    high52 = S / S.rolling(252).max()

    # Information discreteness over the same window as momentum.
    up = (Rl > 0).astype(float).rolling(win).mean()
    down = (Rl < 0).astype(float).rolling(win).mean()
    disc = np.sign(plain) * (down - up)

    out = {"plain": plain, "residual": residual, "high52": high52}
    out = {k: v.where(member) for k, v in out.items()}
    out["_disc"] = disc.where(member)
    return out


def quality_panel(C: pd.DataFrame, month_ends) -> pd.DataFrame:
    stocks = [c for c in C.columns if c not in ("SPY", "SHY")]
    f = mf.fundamental_features(month_ends, stocks)
    return f["gross_prof"].fillna(f["roa"])


def simulate(C: pd.DataFrame, pick) -> pd.Series:
    """pick(date) -> list of tickers to hold from the next day. Monthly, equal weight, costs."""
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
            top = pick(day)
            if top:
                pending = {t: 1 / len(top) for t in top}
    return pd.Series(dict(curve))


def stats(eq: pd.Series, shy: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    rf = shy.pct_change().reindex(r.index).fillna(0)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    seg = lambda a, b: eq.loc[a:b].iloc[-1] / eq.loc[a:b].iloc[0] - 1
    return {"cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1, "vol": r.std() * np.sqrt(252),
            "sharpe": (r - rf).mean() / (r - rf).std() * np.sqrt(252), "dd": (eq / eq.cummax() - 1).min(),
            "h1": seg("2013", "2018"), "h2": seg("2019", "2026"),
            "y2022": seg("2022-01-01", "2022-12-31"), "covid": seg("2020-02-19", "2020-03-23")}


def main():
    C, _ = load_matrix()
    sc = scores(C)
    days = C.index[C.index >= START]
    month_ends = sorted(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    print("loading quality data (SEC)...")
    quality = quality_panel(C, month_ends)

    def top_by(score: pd.Series) -> list[str]:
        return list(score.dropna().sort_values(ascending=False).index[:N_POS])

    def rank(s: pd.Series) -> pd.Series:
        return s.rank(pct=True)

    pickers = {
        "plain": lambda d: top_by(sc["plain"].loc[d]),
        "residual": lambda d: top_by(sc["residual"].loc[d]),
        "high52": lambda d: top_by(sc["high52"].loc[d]),
        "smooth": lambda d: list(sc["_disc"].loc[d, top_by_n(sc["plain"].loc[d], 50)]
                                 .sort_values().index[:N_POS]),
        "mom+quality": lambda d: top_by((rank(sc["plain"].loc[d]) + rank(quality.loc[d])) / 2
                                        if d in quality.index else sc["plain"].loc[d]),
        "resid+quality": lambda d: top_by((rank(sc["residual"].loc[d]) + rank(quality.loc[d])) / 2
                                          if d in quality.index else sc["residual"].loc[d]),
    }

    def top_by_n(score, n):
        return list(score.dropna().sort_values(ascending=False).index[:n])

    shy = C["SHY"].loc[START:]
    spy = C["SPY"].loc[START:] / C["SPY"].loc[START:].iloc[0]
    rows = {"S&P 500": stats(spy, shy)}
    curves = {"S&P 500": spy}
    for name, pick in pickers.items():
        print(f"simulating {name}...")
        curves[name] = simulate(C, pick)
        rows[name] = stats(curves[name], shy)

    print(f"\nTop 10, monthly, after costs, {START:%Y-%m} -> {C.index[-1]:%Y-%m} (survivor-only data)\n")
    print(f"{'':16}{'per yr':>8}{'vol':>7}{'Sharpe':>8}{'max DD':>8}{'2013-18':>9}{'2019-26':>9}{'2022':>7}{'covid':>7}")
    for name, s in rows.items():
        print(f"{name:16}{s['cagr']:+8.1%}{s['vol']:7.1%}{s['sharpe']:8.2f}{s['dd']:8.1%}{s['h1']:+9.0%}"
              f"{s['h2']:+9.0%}{s['y2022']:+7.0%}{s['covid']:+7.0%}")
    pd.DataFrame(curves).to_csv(config.DATA_DIR / "momentum_plus_curves.csv")
    pd.DataFrame(rows).T.to_csv(config.DATA_DIR / "momentum_plus_stats.csv")


if __name__ == "__main__":
    main()
