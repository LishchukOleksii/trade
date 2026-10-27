"""Do analyst upgrades/downgrades and price-target changes predict S&P 500 returns?

    python analyst.py            (first run downloads ~500 tickers' analyst history: slow)

Data: Yahoo Finance's free analyst action history (firm, old/new rating,
old/new price target, timestamp), 2012 - today, for current S&P 500 members.

No look-ahead: every action is traded at the OPEN of the first trading day
AFTER the action's date, even if it was published before the market opened
that day. That gives away any same-day move, but it's what a once-a-day bot
could actually get.

Same honest method as research.py: rules are judged on TRAIN, then only
checked on TEST; t-stats use monthly averages.

Known bias: only companies in the S&P 500 TODAY are included, i.e. the
winners that stayed in. That inflates raw returns for every signal, so the
comparison that matters is signal vs. no-signal within the same stocks
(the "all actions" baseline), not vs. SPY alone.
"""
import io
import logging
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import backtest as bt
import config
from research import fmt, stats

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

ACTIONS_DIR = config.DATA_DIR / "analyst"
ACTIONS_DIR.mkdir(exist_ok=True)
EVENTS_FILE = config.DATA_DIR / "analyst_events.csv"
START = pd.Timestamp("2012-01-01")
SPLIT_DATE = pd.Timestamp("2022-01-01")
HORIZONS = {"1w": 5, "1m": 21}  # trading days


def sp500_tickers() -> list[str]:
    cache = config.DATA_DIR / "sp500.csv"
    if not cache.exists():
        html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                            headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=60).text
        t = pd.read_html(io.StringIO(html))[0]
        t[["Symbol", "Security", "GICS Sector"]].to_csv(cache, index=False)
    return pd.read_csv(cache)["Symbol"].str.replace(".", "-", regex=False).tolist()


def fetch_actions(tickers: list[str]) -> pd.DataFrame:
    frames, todo = [], []
    for t in tickers:
        f = ACTIONS_DIR / f"{t}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, parse_dates=["GradeDate"]))
        else:
            todo.append(t)
    print(f"Analyst history: {len(frames)} cached, {len(todo)} to download")
    for n, t in enumerate(todo, 1):
        for attempt in range(4):
            try:
                u = yf.Ticker(t).upgrades_downgrades
                break
            except Exception:
                time.sleep(20 * (attempt + 1))
        else:
            print(f"  {t}: failed, skipping")
            continue
        u = (u if u is not None else pd.DataFrame()).reset_index()
        u["ticker"] = t
        u.to_csv(ACTIONS_DIR / f"{t}.csv", index=False)
        frames.append(u)
        if n % 50 == 0:
            print(f"  {n}/{len(todo)}")
        time.sleep(0.7)
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    df["GradeDate"] = pd.to_datetime(df["GradeDate"], utc=True).dt.tz_localize(None)
    return df[df["GradeDate"] >= START]


BULL = {"buy", "strong buy", "outperform", "overweight", "market outperform", "sector outperform",
        "positive", "accumulate", "add", "top pick", "conviction buy", "long-term buy", "speculative buy"}
BEAR = {"sell", "strong sell", "underperform", "underweight", "market underperform",
        "sector underperform", "negative", "reduce"}


def grade(g) -> int:
    g = str(g).strip().lower()
    return 1 if g in BULL else -1 if g in BEAR else 0


def build_events() -> pd.DataFrame:
    acts = fetch_actions(sp500_tickers())
    prices = bt.load_prices(sorted(acts["ticker"].unique()) + ["SPY"], START - pd.Timedelta(days=60),
                            pd.Timestamp.now() + pd.Timedelta(days=1))
    spy = prices.pop("SPY")
    acts = acts.sort_values("GradeDate")

    rows = []
    for t, g in acts.groupby("ticker"):
        bars = prices.get(t)
        if bars is None:
            continue
        C, O = bars["Close"].values, bars["Open"].values
        dates = g["GradeDate"].values
        for a in g.itertuples():
            i = bars.index.searchsorted(a.GradeDate.normalize() + pd.Timedelta(days=1))
            if i < 21 or i + max(HORIZONS.values()) >= len(bars):
                continue
            d0 = bars.index[i]
            if d0 - a.GradeDate.normalize() > pd.Timedelta(days=5):
                continue
            prev_close = C[i - 1]
            pt, prior = a.currentPriceTarget, a.priorPriceTarget
            # Other analysts' price-target raises on this stock in the 7 days up to this one.
            lo = np.datetime64(a.GradeDate - pd.Timedelta(days=7))
            window = g[(g["GradeDate"].values >= lo) & (g["GradeDate"].values <= a.GradeDate.to_datetime64())]
            raises = int((window["currentPriceTarget"] > window["priorPriceTarget"] * 1.0001).sum())
            row = {
                "ticker": t, "filed": a.GradeDate, "entry_date": d0, "firm": a.Firm,
                "action": a.Action, "from_grade": a.FromGrade, "to_grade": a.ToGrade,
                "grade_change": grade(a.ToGrade) - grade(a.FromGrade),
                "to_bull": grade(a.ToGrade),
                "pt_change": pt / prior - 1 if prior and prior > 0 and pt and pt > 0 else np.nan,
                "upside": pt / prev_close - 1 if pt and pt > 0 else np.nan,
                "raises_7d": raises,
                "pre_move_1d": prev_close / C[i - 2] - 1,  # reaction already in the price before we buy
            }
            for h, n in HORIZONS.items():
                ret = C[i + n - 1] * bt.COST_OUT / (O[i] * bt.COST_IN) - 1
                w = spy.loc[d0:bars.index[i + n - 1]]
                row[f"ret_{h}"] = ret
                row[f"excess_{h}"] = ret - (w["Close"].iloc[-1] / w["Open"].iloc[0] - 1)
            rows.append(row)
    ev = pd.DataFrame(rows)
    ev.to_csv(EVENTS_FILE, index=False)
    return ev


def load_events(rebuild=False) -> pd.DataFrame:
    if EVENTS_FILE.exists() and not rebuild:
        return pd.read_csv(EVENTS_FILE, parse_dates=["filed", "entry_date"])
    return build_events()


def line(label, d, h):
    tr, te = d[d["filed"] < SPLIT_DATE], d[d["filed"] >= SPLIT_DATE]
    col = f"excess_{h}"
    a = stats(tr.assign(ret=tr[f"ret_{h}"]), col)
    b = stats(te.assign(ret=te[f"ret_{h}"]), col)
    print(f"  {label:44} {fmt(a)}   {fmt(b)}")


SIGNALS = {
    "all analyst actions (baseline)": lambda d: d.index == d.index,
    "upgrade (rating up)": lambda d: d["grade_change"] > 0,
    "downgrade (rating down)": lambda d: d["grade_change"] < 0,
    "initiation at buy": lambda d: (d["action"] == "init") & (d["to_bull"] == 1),
    "price target raised": lambda d: d["pt_change"] > 0,
    "price target cut": lambda d: d["pt_change"] < 0,
    "price target raised >= 10%": lambda d: d["pt_change"] >= 0.10,
    "price target cut >= 10%": lambda d: d["pt_change"] <= -0.10,
    "3+ target raises in 7 days": lambda d: d["raises_7d"] >= 3,
    "upside to target >= 30%": lambda d: d["upside"] >= 0.30,
    "upgrade, stock did NOT already jump (< +2%)": lambda d: (d["grade_change"] > 0) & (d["pre_move_1d"] < 0.02),
}


def main():
    ev = load_events()
    tr, te = ev[ev["filed"] < SPLIT_DATE], ev[ev["filed"] >= SPLIT_DATE]
    print(f"{len(ev)} analyst actions on {ev.ticker.nunique()} S&P 500 stocks, "
          f"{ev.filed.min():%Y-%m} -> {ev.filed.max():%Y-%m}")
    print(f"train {len(tr)} (before {SPLIT_DATE:%Y-%m-%d}) / test {len(te)}")
    print("Events per year:", ev.groupby(ev.filed.dt.year).size().to_dict())
    for h in HORIZONS:
        print(f"\nExcess return vs SPY, held {h} (buy next open, after costs)")
        print(f"  {'signal':44} {'TRAIN':>27}   {'TEST':>27}")
        for label, f in SIGNALS.items():
            line(label, ev[f(ev)], h)


if __name__ == "__main__":
    main()
