"""Machine-learning stock selection on the S&P 500 (after Gu, Kelly & Xiu, 2020).

    python ml_model.py

Question: can ML models that combine many stock characteristics pick next
month's winners better than plain 12-month momentum?

Data: daily prices and volumes of S&P 500 stocks, point-in-time membership
(a stock is only used after the date it joined the index), sampled at each
month end, 2012-2026.

Features (all computed from data available at the month end):
    mom_1m       last month's return (short-term reversal)
    mom_6m       return from 6 to 1 months ago
    mom_12m      return from 12 to 1 months ago (the classic momentum signal)
    chmom        change in momentum: mom_6m minus the return 12 to 6 months ago
    vol_1m       daily volatility over 1 month
    vol_6m       daily volatility over 6 months
    maxret       largest daily return last month ("lottery" effect)
    high52       price relative to its 52-week high
    beta         sensitivity to the S&P 500 over 6 months
    dollar_vol   log average daily traded value (size/liquidity proxy)
    vol_trend    volume last month relative to the last 6 months
    sector       GICS sector (categorical, trees only)
    mkt_mom12, mkt_vol1m   market state (same for all stocks in a month)
Stock features are ranked against the other stocks each month (scaled to
-0.5..0.5), the standard way to make them comparable over time.

Target: the stock's next-month return, as a percentile rank within that month.

Models (settings fixed before the first run, not tuned on test data):
    momentum   score = mom_12m (the live bot's rule, no learning)
    ridge      linear regression with L2 penalty
    gbrt       gradient-boosted trees (sklearn HistGradientBoosting)
    nn         neural network, 2 hidden layers (32, 16), average of 3 seeds

Walk-forward test: for each year 2015-2026, train only on months before that
year, then predict every month of that year. Nothing from the test year is
ever used for training.

Evaluation:
    rank IC      monthly Spearman correlation between predicted and actual
                 returns (0 = no skill; 0.02-0.05 is typical for good signals)
    decile spread  top 10% minus bottom 10% of predictions, per month
    portfolios   top 10 and top 50 stocks, equal weight, monthly, after costs

Known bias (as in momentum.py): stocks later REMOVED from the index are
missing, which flatters all long-only results; compare models with each other.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

import config
from momentum import COST, membership

FIRST_TEST_YEAR = 2015
STOCK_FEATURES = ["mom_1m", "mom_6m", "mom_12m", "chmom", "vol_1m", "vol_6m", "maxret",
                  "high52", "beta", "dollar_vol", "vol_trend"]
MARKET_FEATURES = ["mkt_mom12", "mkt_vol1m"]
OUT = config.DATA_DIR / "ml"


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    sp = pd.read_csv(config.DATA_DIR / "sp500.csv")
    tickers = sp["Symbol"].str.replace(".", "-", regex=False).tolist()
    close, vol = {}, {}
    for t in tickers + ["SPY", "SHY"]:
        f = config.DATA_DIR / "prices" / f"{t}.csv"
        if f.exists():
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            close[t], vol[t] = d["Close"], d["Volume"]
    C, V = pd.DataFrame(close), pd.DataFrame(vol)
    days = C["SPY"].dropna().index
    C, V = C.reindex(days).loc["2011-01-01":], V.reindex(days).loc["2011-01-01":]
    sector = dict(zip(tickers, sp["GICS Sector"]))
    return C, V, pd.Series(sector)


def build_dataset(C: pd.DataFrame, V: pd.DataFrame, sector: pd.Series, extra: dict | None = None,
                  period: str = "M") -> pd.DataFrame:
    """period "M": decide at month ends, predict next month; "W": weekly (Fridays)."""
    stocks = [c for c in C.columns if c not in ("SPY", "SHY")]
    S, Vs = C[stocks], V[stocks]
    R = S.pct_change(fill_method=None)
    m = C["SPY"].pct_change()

    feats = {
        "mom_1m": S / S.shift(21) - 1,
        "mom_6m": S.shift(21) / S.shift(126) - 1,
        "mom_12m": S.shift(21) / S.shift(252) - 1,
        "vol_1m": R.rolling(21).std(),
        "vol_6m": R.rolling(126).std(),
        "maxret": R.rolling(21).max(),
        "high52": S / S.rolling(252).max(),
        "dollar_vol": np.log((S * Vs).rolling(21).mean().replace(0, np.nan)),
        "vol_trend": Vs.rolling(21).mean() / Vs.rolling(126).mean(),
    }
    feats["chmom"] = feats["mom_6m"] - (S.shift(126) / S.shift(252) - 1)
    cov = R.mul(m, axis=0).rolling(126).mean() - R.rolling(126).mean().mul(m.rolling(126).mean(), axis=0)
    feats["beta"] = cov.div(m.rolling(126).var(ddof=0), axis=0)

    days = S.index
    month_ends = pd.Series(days, index=days).groupby(days.to_period(period)).max().values
    member = membership(S.index, stocks).loc[month_ends]
    Sm = S.loc[month_ends]
    fwd = Sm.shift(-1) / Sm - 1                      # next month's return

    rows = []
    for name, f in feats.items():
        rows.append(f.loc[month_ends].where(member).stack(future_stack=True).rename(name))
    for name, f in (extra or {}).items():
        f = f.reindex(index=month_ends, columns=stocks)
        rows.append(f.where(member).stack(future_stack=True).rename(name))
    df = pd.concat(rows, axis=1)
    df["fwd_ret"] = fwd.where(member).stack(future_stack=True)
    df.index.names = ["date", "ticker"]
    df = df.reset_index()
    df["mkt_mom12"] = df["date"].map(C["SPY"].shift(21) / C["SPY"].shift(252) - 1)
    df["mkt_vol1m"] = df["date"].map(m.rolling(21).std())
    df["sector"] = df["ticker"].map(sector).astype("category").cat.codes
    df = df.dropna(subset=STOCK_FEATURES + MARKET_FEATURES)
    df = df[df["date"] >= "2012-06-01"]

    # Rank-normalise stock features within each month; target = percentile of next-month return.
    g = df.groupby("date")
    for f in STOCK_FEATURES:
        df[f] = g[f].rank(pct=True) - 0.5
    for f in (extra or {}):
        df[f] = (g[f].rank(pct=True) - 0.5).fillna(0.0)   # missing = middle of the pack
    df["target"] = g["fwd_ret"].rank(pct=True) - 0.5
    return df.reset_index(drop=True)


def models():
    return {
        "ridge": lambda: Ridge(alpha=1.0),
        "gbrt": lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
            l2_regularization=1.0,
            random_state=0),
        "nn": lambda: [MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3,
                                    max_iter=200, early_stopping=True, random_state=s) for s in range(3)],
    }


def walk_forward(df: pd.DataFrame, X_all: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    X_all = X_all or STOCK_FEATURES + MARKET_FEATURES
    preds = df[["date", "ticker", "fwd_ret"]].copy()
    preds["momentum"] = df["mom_12m"]
    for name in models():
        preds[name] = np.nan
    last_year = df["date"].dt.year.max()
    for year in range(FIRST_TEST_YEAR, last_year + 1):
        test = df["date"].dt.year == year
        first_test = df.loc[test, "date"].min()
        train = (df["date"] < first_test) & df["target"].notna()
        # (the row just before first_test has a target that is known by first_test's close)
        Xtr, ytr = df.loc[train, X_all], df.loc[train, "target"]
        if verbose:
            print(f"  {year}: train {train.sum():6d} rows (to {df.loc[train, 'date'].max():%Y-%m}), "
                  f"test {test.sum():5d} rows")
        for name, make in models().items():
            if name == "gbrt":
                mdl = make().set_params(categorical_features=[len(X_all)])  # sector is last
                mdl.fit(df.loc[train, X_all + ["sector"]], ytr)
                preds.loc[test, name] = mdl.predict(df.loc[test, X_all + ["sector"]])
            elif name == "nn":
                nets = [n.fit(Xtr, ytr) for n in make()]
                preds.loc[test, name] = np.mean([n.predict(df.loc[test, X_all]) for n in nets], axis=0)
            else:
                preds.loc[test, name] = make().fit(Xtr, ytr).predict(df.loc[test, X_all])
    return preds[preds["date"].dt.year >= FIRST_TEST_YEAR]


def evaluate(preds: pd.DataFrame, C: pd.DataFrame):
    month_ends = sorted(preds["date"].unique())
    spy_m = C["SPY"].reindex(month_ends)
    shy_m = C["SHY"].reindex(month_ends)
    spy_ret = (spy_m.shift(-1) / spy_m - 1).dropna()
    shy_ret = (shy_m.shift(-1) / shy_m - 1).reindex(spy_ret.index)
    scored = preds.dropna(subset=["fwd_ret"])

    print("\nPrediction quality, out of sample (each month: ~480 stocks)")
    print(f"  {'model':10}{'rank IC':>9}{'t-stat':>8}{'IC>0':>7}{'decile spread/yr':>18}")
    for name in ["momentum", "ridge", "gbrt", "nn"]:
        ic = scored.groupby("date").apply(lambda g: spearmanr(g[name], g["fwd_ret"]).statistic)
        spread = scored.groupby("date").apply(
            lambda g: g.loc[g[name] >= g[name].quantile(.9), "fwd_ret"].mean()
            - g.loc[g[name] <= g[name].quantile(.1), "fwd_ret"].mean())
        print(f"  {name:10}{ic.mean():+9.3f}{ic.mean() / ic.std() * np.sqrt(len(ic)):8.1f}"
              f"{(ic > 0).mean():7.0%}{(1 + spread).prod() ** (12 / len(spread)) - 1:+18.1%}")

    def portfolio(name, n):
        rets, prev = [], set()
        for d, g in scored.groupby("date"):
            top = set(g.nlargest(n, name)["ticker"])
            turnover = len(top - prev) / n * 2 if prev else 1.0   # sells + buys, as share of portfolio
            rets.append((d, g[g["ticker"].isin(top)]["fwd_ret"].mean() - COST * turnover))
            prev = top
        return pd.Series(dict(rets))

    def summary(r):
        r = r.reindex(spy_ret.index).dropna()
        eq = (1 + r).cumprod()
        yrs = len(r) / 12
        ex = r - shy_ret.reindex(r.index)
        half = lambda a, b: (1 + r.loc[a:b]).prod() - 1
        return (f"{eq.iloc[-1] ** (1 / yrs) - 1:+8.1%}{r.std() * np.sqrt(12):7.1%}"
                f"{ex.mean() / ex.std() * np.sqrt(12):8.2f}{(eq / eq.cummax() - 1).min():8.1%}"
                f"{half('2015', '2020'):+9.0%}{half('2021', '2026'):+9.0%}")

    print(f"\nPortfolios, after costs, {spy_ret.index[0]:%Y-%m} -> {spy_ret.index[-1]:%Y-%m}")
    print(f"  {'':22}{'per yr':>8}{'vol':>7}{'Sharpe':>8}{'max DD':>8}{'2015-20':>9}{'2021-26':>9}")
    print(f"  {'S&P 500':22}{summary(spy_ret)}")
    results = {}
    for n in (10, 50):
        for name in ["momentum", "ridge", "gbrt", "nn"]:
            results[(name, n)] = portfolio(name, n)
            print(f"  {f'{name}, top {n}':22}{summary(results[(name, n)])}")
    pd.DataFrame({f"{k[0]}_top{k[1]}": v for k, v in results.items()}).assign(SPY=spy_ret).to_csv(
        OUT / "monthly_returns.csv")


def main():
    OUT.mkdir(exist_ok=True)
    C, V, sector = load()
    print("Building dataset...")
    df = build_dataset(C, V, sector)
    print(f"{len(df)} stock-months, {df['ticker'].nunique()} stocks, "
          f"{df['date'].min():%Y-%m} -> {df['date'].max():%Y-%m}")
    print("Walk-forward training:")
    preds = walk_forward(df)
    preds.to_csv(OUT / "predictions.csv", index=False)
    evaluate(preds, C)


if __name__ == "__main__":
    main()
