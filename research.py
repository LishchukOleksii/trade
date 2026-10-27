"""Which signal features actually predict returns? Run prepare_data.py first.

    python research.py

Every signal becomes one "event": buy at the next open after the filing,
sell at the close 21 trading days later (~30 calendar days), after costs.
Each candidate feature is computed using only data available before the buy.

To avoid fooling ourselves, events are split by date:
    TRAIN  filings before SPLIT_DATE  -> look for rules here
    TEST   filings after SPLIT_DATE   -> only check rules here, never tune on it
A feature is only worth using if it works in BOTH periods.

t-stats are computed over monthly averages, because signals in the same
month share the same market moves and aren't independent.
"""
import json
import re

import numpy as np
import pandas as pd
import requests

import backtest as bt
import config
from data_sources import SEC_HEADERS, fetch_sectors
from signals import score_trades

START = pd.Timestamp("2004-01-01")
DAYS = (pd.Timestamp.now().normalize() - START).days
SPLIT_DATE = pd.Timestamp("2016-01-01")
PERIODS = [  # market regimes, defined by calendar, not by how the strategy did
    ("2004-06 pre-crisis bull", "2004-01-01", "2007-06-30"),
    ("2007-09 financial crisis", "2007-07-01", "2009-03-09"),
    ("2009 crash recovery", "2009-03-10", "2009-12-31"),
    ("2010-19 long bull market", "2010-01-01", "2019-12-31"),
    ("2020 covid crash+rebound", "2020-01-01", "2020-12-31"),
    ("2021-26 recent", "2021-01-01", "2026-12-31"),
]
HORIZON = 21  # trading days
EVENTS_FILE = config.DATA_DIR / "events.csv"


def build_events() -> pd.DataFrame:
    raw = bt.load_history(DAYS, refresh=False)
    sig = score_trades(raw)
    start = raw["filed"].min() - pd.Timedelta(days=400)
    prices = bt.load_prices(sorted(set(sig["ticker"]) | {"SPY", "IWM"}), start,
                            pd.Timestamp.now() + pd.Timedelta(days=1))
    spy, iwm = prices.pop("SPY"), prices.pop("IWM")
    spy_sma200 = spy["Close"].rolling(200).mean()

    owner = current_ticker_owners()
    sig["year"] = sig["filed"].dt.year
    coverage = sig.groupby("year").size().to_frame("signals")
    dropped = {"no_prices": [], "ticker_reused": []}

    rows = []
    for s in sig.itertuples():
        bars = prices.get(s.ticker)
        if bars is None:
            dropped["no_prices"].append(s.year)
            continue
        if not same_company(s.company, owner.get(s.ticker, "")):
            dropped["ticker_reused"].append(s.year)
            continue
        i = bt.entry_index(bars, s.filed)
        if i is None or i < 130 or i + HORIZON >= len(bars):
            continue
        if bars.index[i] - s.filed.normalize() > pd.Timedelta(days=7):
            continue  # price history has a gap (e.g. relisted company): not tradable then
        C, H, O, V = bars["Close"].values, bars["High"].values, bars["Open"].values, bars["Volume"].values
        d0, d1 = bars.index[i], bars.index[i + HORIZON - 1]
        entry, exit_ = O[i], C[i + HORIZON - 1]
        ret = exit_ * bt.COST_OUT / (entry * bt.COST_IN) - 1

        def bench(b):
            w = b.loc[d0:d1]
            return w["Close"].iloc[-1] / w["Open"].iloc[0] - 1 if len(w) else np.nan

        daily = np.diff(np.log(C[max(0, i - 61):i]))
        prev = spy.index[spy.index < d0]
        rows.append({
            "ticker": s.ticker, "filed": s.filed, "entry_date": d0, "exit_date": d1,
            "who_all": s.who_all, "score": s.score, "role": s.role, "size_pts": s.size_pts,
            "conviction_pts": s.conviction_pts, "cluster": s.cluster, "value_usd": s.value_usd,
            "ret": ret, "excess": ret - bench(spy), "excess_iwm": ret - bench(iwm),
            # --- candidate features (all known before the buy) ---
            "price": C[i - 1],
            "mom_1m": C[i - 1] / C[i - 22] - 1,
            "mom_3m": C[i - 1] / C[i - 64] - 1,
            "mom_6m": C[i - 1] / C[i - 127] - 1,
            "dist_52w_high": C[i - 1] / H[max(0, i - 252):i].max() - 1,
            "volatility": daily.std() * np.sqrt(252) if len(daily) > 10 else np.nan,
            "dollar_volume": np.median(C[i - 20:i] * V[i - 20:i]),
            "buy_vs_volume": s.value_usd / max(np.median(C[i - 20:i] * V[i - 20:i]), 1),
            "run_since_trade": C[i - 1] / s.price - 1,   # move already made since the insider bought
            "filing_lag": (s.filed.normalize() - s.traded.normalize()).days,
            "market_uptrend": float(spy["Close"].loc[prev[-1]] > spy_sma200.loc[prev[-1]]) if len(prev) else np.nan,
        })
    ev = pd.DataFrame(rows)
    sectors = fetch_sectors(sorted(ev["ticker"].unique()))
    ev = ev.merge(sectors[["ticker", "sector", "industry"]], on="ticker", how="left")
    ev["sector"] = ev["sector"].fillna("Unknown").str.replace(r"^\d+\s*", "", regex=True)

    # How many signals per year could not be tested, and why. Missing prices are
    # mostly delisted companies (bankrupt or acquired), so the results are biased
    # upward in years where many are missing: report this alongside the results.
    for reason, years in dropped.items():
        coverage[reason] = pd.Series(years, dtype=int).value_counts()
    coverage = coverage.fillna(0).astype(int)
    coverage["tested"] = ev.groupby(ev["filed"].dt.year).size()
    coverage = coverage.fillna(0).astype(int)
    coverage.to_csv(config.DATA_DIR / "coverage_by_year.csv")
    return add_track_records(ev)


def current_ticker_owners() -> dict[str, str]:
    """Ticker -> company that holds it TODAY, from SEC's free list."""
    cache = config.DATA_DIR / "sec_company_tickers.json"
    if not cache.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=SEC_HEADERS, timeout=60)
        cache.write_text(r.text)
    data = json.loads(cache.read_text())
    return {v["ticker"].upper(): v["title"] for v in data.values()}


_FILLER = {"the", "inc", "corp", "corporation", "co", "company", "ltd", "plc", "group",
           "holdings", "holding", "de", "new", "n.v.", "nv", "sa", "lp", "llc", "&"}


def _name_words(name: str) -> list[str]:
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
    return [w for w in words if w not in _FILLER]


def same_company(filing_name: str, current_owner: str) -> bool:
    """Is the ticker still held by the company in the filing?

    Catches reused tickers (2008 "WM" = Washington Mutual, now Waste Management).
    Tickers not on SEC's current list are kept: they are usually delisted
    companies that Yahoo has no prices for anyway. Renamed companies
    (Facebook -> Meta) get dropped, which is the safe direction.
    """
    if not current_owner:
        return True
    a, b = _name_words(filing_name), _name_words(current_owner)
    return bool(a and b) and (a[0] == b[0] or a[0] in b or b[0] in a)


def add_track_records(ev: pd.DataFrame) -> pd.DataFrame:
    """For each event: how did this insider's / this company's EARLIER buys do?

    Only past events whose exit date is before the current filing are used,
    so there's no peeking at outcomes we wouldn't have known yet.
    """
    per_insider = (ev[["who_all", "exit_date", "excess"]]
                   .assign(who=lambda d: d["who_all"].str.split("|")).explode("who"))
    by_who = {w: g.sort_values("exit_date") for w, g in per_insider.groupby("who")}
    by_tic = {t: g.sort_values("exit_date") for t, g in ev.groupby("ticker")}

    ins_n, ins_avg, co_n, co_avg = [], [], [], []
    for e in ev.itertuples():
        past = [by_who[w][by_who[w]["exit_date"] < e.filed] for w in e.who_all.split("|")]
        past = pd.concat(past) if past else pd.DataFrame(columns=["excess"])
        ins_n.append(len(past))
        ins_avg.append(past["excess"].mean() if len(past) else np.nan)
        cp = by_tic[e.ticker]
        cp = cp[cp["exit_date"] < e.filed]
        co_n.append(len(cp))
        co_avg.append(cp["excess"].mean() if len(cp) else np.nan)
    return ev.assign(insider_prior_n=ins_n, insider_prior_excess=ins_avg,
                     company_prior_n=co_n, company_prior_excess=co_avg)


def load_events(rebuild: bool = False) -> pd.DataFrame:
    if EVENTS_FILE.exists() and not rebuild:
        return pd.read_csv(EVENTS_FILE, parse_dates=["filed", "entry_date", "exit_date"])
    ev = build_events()
    ev.to_csv(EVENTS_FILE, index=False)
    return ev


def stats(e: pd.DataFrame, col: str = "excess") -> dict:
    """Mean, t-stat over monthly means, n."""
    if len(e) == 0:
        return {"n": 0, "mean": np.nan, "t": np.nan, "win": np.nan}
    m = e.groupby(e["filed"].dt.to_period("M"))[col].mean()
    t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 and m.std() > 0 else np.nan
    return {"n": len(e), "mean": e[col].mean(), "t": t, "win": (e["ret"] > 0).mean()}


def fmt(st: dict) -> str:
    if st["n"] == 0:
        return f"{'-':>27}"
    return f"{st['n']:5d} {st['mean']:+7.2%} t={st['t']:+5.1f} win={st['win']:.0%}"


def bucket_report(ev: pd.DataFrame, col: str, q: int = 5):
    train, test = ev[ev["filed"] < SPLIT_DATE], ev[ev["filed"] >= SPLIT_DATE]
    x = train[col].dropna()
    if x.nunique() <= q:
        edges = sorted(x.unique())
        groups = [(f"= {v:g}", lambda d, v=v: d[col] == v) for v in edges]
    else:
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
        cuts[0], cuts[-1] = -np.inf, np.inf
        groups = [(f"{lo:>9.3g} .. {hi:<9.3g}", lambda d, lo=lo, hi=hi: d[col].gt(lo) & d[col].le(hi))
                  for lo, hi in zip(cuts[:-1], cuts[1:])]
    print(f"\n{col}  (excess return vs SPY per trade)")
    print(f"  {'bucket':22} {'TRAIN':>27}   {'TEST':>27}")
    for label, f in groups:
        print(f"  {label:22} {fmt(stats(train[f(train)]))}   {fmt(stats(test[f(test)]))}")


def main():
    ev = load_events()
    train, test = ev[ev["filed"] < SPLIT_DATE], ev[ev["filed"] >= SPLIT_DATE]
    print(f"{len(ev)} events {ev.filed.min():%Y-%m} -> {ev.filed.max():%Y-%m}; "
          f"train {len(train)} / test {len(test)} (split {SPLIT_DATE:%Y-%m-%d})")
    print(f"All signals vs SPY  train: {fmt(stats(train))}   test: {fmt(stats(test))}")
    print(f"All signals vs IWM  train: {fmt(stats(train, 'excess_iwm'))}   "
          f"test: {fmt(stats(test, 'excess_iwm'))}")

    print(f"\nBy market period  (per trade, 21 trading days, after costs)")
    print(f"  {'period':28} {'vs SPY':>27}   {'vs IWM (small caps)':>27}")
    for name, lo, hi in PERIODS:
        p = ev[ev["filed"].between(lo, hi)]
        print(f"  {name:28} {fmt(stats(p))}   {fmt(stats(p, 'excess_iwm'))}")

    cov_file = config.DATA_DIR / "coverage_by_year.csv"
    cov = pd.read_csv(cov_file, index_col=0) if cov_file.exists() else pd.DataFrame()
    print(f"\nBy year  (signals = filtered insider buys; no_prices = mostly delisted/bankrupt,"
          f" so results for years with many are biased upward)")
    print(f"  {'year':6} {'signals':>7} {'no_prices':>9} {'reused':>6}  {'vs SPY':>27}   {'vs IWM':>27}")
    for y, p in ev.groupby(ev["filed"].dt.year):
        c = cov.loc[y] if y in cov.index else {}
        print(f"  {y:<6} {c.get('signals', 0):7} {c.get('no_prices', 0):9} {c.get('ticker_reused', 0):6}  "
              f"{fmt(stats(p))}   {fmt(stats(p, 'excess_iwm'))}")

    for col in ["score", "role", "cluster", "conviction_pts", "size_pts", "price",
                "mom_1m", "mom_3m", "mom_6m", "dist_52w_high", "volatility", "dollar_volume",
                "buy_vs_volume", "run_since_trade", "filing_lag", "market_uptrend",
                "insider_prior_excess", "company_prior_excess"]:
        bucket_report(ev, col)

    print("\nsector  (excess vs SPY)")
    print(f"  {'sector':28} {'TRAIN':>27}   {'TEST':>27}")
    for sec in ev["sector"].value_counts().index:
        if (ev["sector"] == sec).sum() < 100:
            continue
        print(f"  {sec[:28]:28} {fmt(stats(train[train.sector == sec]))}   "
              f"{fmt(stats(test[test.sector == sec]))}")


if __name__ == "__main__":
    main()
