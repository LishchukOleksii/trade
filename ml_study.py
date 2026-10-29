"""Feature and model study, weekly horizon, S&P 500 point-in-time, 2015-2026.

    python ml_study.py            (about 30-60 minutes; results in data/ml/study_*.csv)

Everything below was fixed before the first run.

A. Feature groups (gradient-boosted trees, default settings): add one group
   at a time to the 13 base price/volume features and measure out-of-sample
   prediction quality. Answers: which data carries information?
B. Models, all 35 features (no feature selection on test data):
     ridge        linear baseline
     gbrt         boosted trees, default settings (as in ml_model.py)
     gbrt_tuned   boosted trees, settings chosen INSIDE each training window:
                  the last 104 weeks of the training data are held out, 4
                  candidate settings are compared on them, the best is refit
                  on the whole window. Test years are never used for tuning.
     nn           neural network (64, 32), average of 3 seeds
     ensemble     average of the within-week ranks of ridge, gbrt_tuned and nn
C. Permutation importance: a gbrt_tuned model trained on data before 2021 is
   scored on 2021-2026; each feature is shuffled across stocks within each week
   and the drop in rank IC is recorded.
D. Portfolios: 20 stocks, sell when a stock leaves the top 100, equal weight,
   entry at Monday open and at Monday close, costs with a USD balance (0.10%)
   and full (0.25%), against weekly reversal and the S&P 500 over the same days.

Walk-forward as in ml_model.py: each test year uses a model trained only on
earlier weeks.
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

import config
import ml_features as mf
import ml_features2 as f2
import ml_model as mm
import ml_robust as rb
from momentum import COST

OUT = config.DATA_DIR / "ml"
BASE = mm.STOCK_FEATURES + mm.MARKET_FEATURES
GROUPS = {
    "price+ (7 new)": f2.NEW_PRICE,
    "industry": f2.NEW_INDUSTRY,
    "seasonality": f2.NEW_SEASON,
    "analyst": mf.GROUPS["analyst"],
    "insider": mf.GROUPS["insider"],
    "fundamental + earnings": mf.GROUPS["fundamental"] + f2.NEW_EARNINGS,
}
ALL = BASE + sum(GROUPS.values(), [])
GRID = [dict(max_leaf_nodes=l, min_samples_leaf=m) for l in (15, 63) for m in (200, 2000)]
VALID_WEEKS = 104


def gbrt(n_feat: int, **kw):
    p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
             l2_regularization=1.0, random_state=0, categorical_features=[n_feat])
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def weekly_ic(dates, pred, fwd) -> pd.Series:
    d = pd.DataFrame({"date": dates, "p": pred, "y": fwd}).dropna()
    return d.groupby("date").apply(lambda g: spearmanr(g["p"], g["y"]).statistic)


def build() -> pd.DataFrame:
    cache = OUT / "study_dataset.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    C, V, sector = mm.load()
    days = C.index
    weeks = pd.Series(days, index=days).groupby(days.to_period("W")).max().values
    tickers = [c for c in C.columns if c not in ("SPY", "SHY")]
    print("features: analyst, insider, fundamentals...")
    extra = mf.all_features(weeks, tickers)
    print("features: price, industry, seasonality...")
    extra.update(f2.price_features(weeks, tickers, sector))
    print("features: earnings (SEC quarterly)...")
    extra.update(f2.earnings_features(weeks, tickers))
    df = mm.build_dataset(C, V, sector, extra, period="W")
    OUT.mkdir(exist_ok=True)
    df.to_pickle(cache)
    return df


def walk(df, feats, kind) -> pd.Series:
    """Out-of-sample predictions 2015-2026 for one model kind and feature list."""
    pred = pd.Series(np.nan, index=df.index)
    for year in range(mm.FIRST_TEST_YEAR, df["date"].dt.year.max() + 1):
        test = df["date"].dt.year == year
        first = df.loc[test, "date"].min()
        train = df["date"] < first
        Xtr, ytr = df.loc[train, feats], df.loc[train, "target"]
        Xte = df.loc[test, feats]
        if kind == "ridge":
            pred[test] = Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte)
        elif kind == "gbrt":
            cols = feats + ["sector"]
            pred[test] = gbrt(len(feats)).fit(df.loc[train, cols], ytr).predict(df.loc[test, cols])
        elif kind == "gbrt_tuned":
            cols = feats + ["sector"]
            cut = sorted(df.loc[train, "date"].unique())[-VALID_WEEKS]
            fit_part, val_part = train & (df["date"] < cut), train & (df["date"] >= cut)
            best, best_ic = None, -np.inf
            for g in GRID:
                m = gbrt(len(feats), **g).fit(df.loc[fit_part, cols], df.loc[fit_part, "target"])
                ic = weekly_ic(df.loc[val_part, "date"], m.predict(df.loc[val_part, cols]),
                               df.loc[val_part, "fwd_ret"]).mean()
                if ic > best_ic:
                    best, best_ic = g, ic
            print(f"    {year}: chose {best} (validation IC {best_ic:+.3f})")
            pred[test] = gbrt(len(feats), **best).fit(df.loc[train, cols], ytr).predict(df.loc[test, cols])
        elif kind == "nn":
            nets = [MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                                 max_iter=200, early_stopping=True, random_state=s).fit(Xtr, ytr)
                    for s in range(3)]
            pred[test] = np.mean([n.predict(Xte) for n in nets], axis=0)
    return pred


def quality(df, pred) -> dict:
    t = df["date"].dt.year >= mm.FIRST_TEST_YEAR
    ic = weekly_ic(df.loc[t, "date"], pred[t], df.loc[t, "fwd_ret"])
    d = pd.DataFrame({"date": df.loc[t, "date"], "p": pred[t], "y": df.loc[t, "fwd_ret"]}).dropna()
    spread = d.groupby("date").apply(lambda g: g.loc[g["p"] >= g["p"].quantile(.9), "y"].mean()
                                     - g.loc[g["p"] <= g["p"].quantile(.1), "y"].mean())
    halves = {h: ic[(ic.index.year >= a) & (ic.index.year <= b)].mean()
              for h, (a, b) in {"ic_2015_20": (2015, 2020), "ic_2021_26": (2021, 2026)}.items()}
    return {"IC": ic.mean(), "t": ic.mean() / ic.std() * np.sqrt(len(ic)),
            "spread/yr": (1 + spread).prod() ** (52 / len(spread)) - 1, **halves}


def stage_a(df):
    rows = []
    sets = {"base (13)": BASE, **{f"base + {k}": BASE + v for k, v in GROUPS.items()}, "all (35)": ALL}
    for name, feats in sets.items():
        t0 = time.time()
        q = quality(df, walk(df, feats, "gbrt"))
        rows.append({"features": name, **q})
        print(f"  {name:32} IC {q['IC']:+.4f} (t {q['t']:4.1f})  spread {q['spread/yr']:+6.1%}/yr  "
              f"[{time.time() - t0:.0f}s]")
    pd.DataFrame(rows).to_csv(OUT / "study_a_features.csv", index=False)


def stage_b(df) -> pd.DataFrame:
    preds = df[["date", "ticker", "fwd_ret"]].copy()
    preds["reversal"] = -df["mom_1m"]
    for kind in ["ridge", "gbrt", "gbrt_tuned", "nn"]:
        t0 = time.time()
        print(f"  training {kind}...")
        preds[kind] = walk(df, ALL, kind)
        print(f"  {kind} done [{time.time() - t0:.0f}s]")
    rank = lambda c: preds.groupby("date")[c].rank(pct=True)
    preds["ensemble"] = (rank("ridge") + rank("gbrt_tuned") + rank("nn")) / 3
    preds = preds[preds["date"].dt.year >= mm.FIRST_TEST_YEAR]
    preds.to_csv(OUT / "study_b_predictions.csv", index=False)
    rows = []
    for m in ["reversal", "ridge", "gbrt", "gbrt_tuned", "nn", "ensemble"]:
        q = quality(df.loc[preds.index], preds[m])
        rows.append({"model": m, **q})
        print(f"  {m:12} IC {q['IC']:+.4f} (t {q['t']:4.1f})  2015-20 {q['ic_2015_20']:+.4f}  "
              f"2021-26 {q['ic_2021_26']:+.4f}  spread {q['spread/yr']:+6.1%}/yr")
    pd.DataFrame(rows).to_csv(OUT / "study_b_models.csv", index=False)
    return preds


def stage_c(df):
    cols = ALL + ["sector"]
    train = df["date"] < "2021-01-01"
    test = (df["date"] >= "2021-01-01") & df["fwd_ret"].notna()
    cut = sorted(df.loc[train, "date"].unique())[-VALID_WEEKS]
    best, best_ic = None, -np.inf
    for g in GRID:
        m = gbrt(len(ALL), **g).fit(df.loc[train & (df["date"] < cut), cols], df.loc[train & (df["date"] < cut), "target"])
        v = train & (df["date"] >= cut)
        ic = weekly_ic(df.loc[v, "date"], m.predict(df.loc[v, cols]), df.loc[v, "fwd_ret"]).mean()
        if ic > best_ic:
            best, best_ic = g, ic
    model = gbrt(len(ALL), **best).fit(df.loc[train, cols], df.loc[train, "target"])
    X = df.loc[test, cols].copy()
    base_ic = weekly_ic(df.loc[test, "date"], model.predict(X), df.loc[test, "fwd_ret"]).mean()
    rng = np.random.default_rng(0)
    rows = []
    for f in cols:
        Xp = X.copy()
        Xp[f] = Xp.groupby(df.loc[test, "date"])[f].transform(lambda s: rng.permutation(s.values))
        drop = base_ic - weekly_ic(df.loc[test, "date"], model.predict(Xp), df.loc[test, "fwd_ret"]).mean()
        rows.append({"feature": f, "ic_drop": drop})
    imp = pd.DataFrame(rows).sort_values("ic_drop", ascending=False)
    imp.to_csv(OUT / "study_c_importance.csv", index=False)
    print(f"  model trained to 2020, settings {best}, 2021-26 IC {base_ic:+.4f}")
    for r in imp.head(15).itertuples():
        print(f"  {r.feature:16} {r.ic_drop:+.4f}")


def stage_d(preds: pd.DataFrame, models=None, out_file="study_d_portfolios.csv"):
    models = models or ["reversal", "ridge", "gbrt", "gbrt_tuned", "nn", "ensemble"]
    C, _, _ = mm.load()
    wk = pd.DatetimeIndex(sorted(preds["date"].unique()))
    days = C.index
    nxt = [days[i + 1] if (i := days.searchsorted(w)) + 1 < len(days) else pd.NaT for w in wk]
    S = C.drop(columns=["SPY", "SHY"])
    O = rb.load_open(list(S.columns) + ["SPY"]).reindex(days)
    rows = []
    for entry in ["open", "close"]:
        px = (O if entry == "open" else C).reindex(nxt).set_axis(wk)
        fwd = (S.reindex(wk).shift(-1) / px[S.columns] - 1).stack(future_stack=True)
        fwd.index.names = ["date", "ticker"]
        p = preds.drop(columns="fwd_ret").set_index(["date", "ticker"]).join(fwd.rename("fwd_ret"))
        p = p.reset_index().dropna(subset=["fwd_ret"])
        spy = (C["SPY"].reindex(wk).shift(-1) / px["SPY"] - 1).dropna()

        def stats(r):
            r = r.reindex(spy.index).dropna()
            eq = (1 + r).cumprod()
            return (eq.iloc[-1] ** (52 / len(r)) - 1, r.mean() / r.std() * np.sqrt(52), (eq / eq.cummax() - 1).min(),
                    (1 + r.loc["2015":"2020"]).prod() - 1, (1 + r.loc["2021":"2026"]).prod() - 1)

        s = stats(spy)
        rows.append({"entry": entry, "model": "S&P 500", "usd": s[0], "full": np.nan, "sharpe": s[1],
                     "dd": s[2], "h1": s[3], "h2": s[4]})
        for m in models:
            t = rb.trade(p, m, 20, "equal", pd.DataFrame())
            usd = stats(t["gross"] - rb.USD_COST * t["turnover"])
            rows.append({"entry": entry, "model": m, "usd": usd[0],
                         "full": stats(t["gross"] - COST * t["turnover"])[0], "sharpe": usd[1],
                         "dd": usd[2], "h1": usd[3], "h2": usd[4]})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / out_file, index=False)
    print(f"  {'entry':6}{'model':12}{'USD cost':>9}{'full':>8}{'Sharpe':>8}{'max DD':>8}{'2015-20':>9}{'2021-26':>9}")
    for r in res.itertuples():
        print(f"  {r.entry:6}{r.model:12}{r.usd:+9.1%}{'' if pd.isna(r.full) else f'{r.full:+8.1%}':>8}"
              f"{r.sharpe:8.2f}{r.dd:8.1%}{r.h1:+9.0%}{r.h2:+9.0%}")


def main():
    stages = sys.argv[1:] or ["a", "b", "c", "d"]
    df = build()
    print(f"{len(df)} stock-weeks, {len(ALL)} features\n")
    if "a" in stages:
        print("A. Feature groups (boosted trees, default settings)")
        stage_a(df)
    preds = None
    if "b" in stages:
        print("\nB. Models (all features)")
        preds = stage_b(df)
    if "c" in stages:
        print("\nC. Permutation importance (tuned boosted trees)")
        stage_c(df)
    if "d" in stages:
        print("\nD. Portfolios: 20 stocks, sell outside top 100, equal weight")
        if preds is None:
            preds = pd.read_csv(OUT / "study_b_predictions.csv", parse_dates=["date"])
        stage_d(preds)


if __name__ == "__main__":
    main()
