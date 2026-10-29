"""Extra ML features from data collected earlier: analysts, insiders, fundamentals.

Every feature is point-in-time: at a month end it only uses what was public
before that day.

Analysts (data/analyst/*.csv, Yahoo Finance, from 2012):
    an_n_1m          number of analyst actions in the last 30 days (attention)
    an_pt_net_1m     price-target raises minus cuts, last 30 days
    an_pt_chg_1m     average % change of price targets, last 30 days
    an_grade_net_3m  rating upgrades minus downgrades, last 91 days
Insiders (OpenInsider purchases >= $25k, data/insider_history_*.csv):
    ins_n_3m         insider purchase filings, last 91 days
    ins_value_3m     log of total $ bought, last 91 days
    ins_exec_3m      1 if a CEO/CFO/President bought in the last 91 days
Fundamentals (SEC XBRL "frames" API, annual figures, free):
    roa              net income / total assets (profitability)
    gross_prof       gross profit / total assets (Novy-Marx 2013)
    asset_growth     growth of total assets over the year (Cooper, Gulen & Schill 2008)
    leverage         total liabilities / total assets
    An annual figure is used only from 4 months after the calendar year it
    covers (10-K filing deadlines are 60-90 days). Price-based ratios
    (P/E, book-to-market) are left out on purpose: Yahoo prices are adjusted
    for later stock splits but filings are not, so those ratios would be wrong.
"""
import json
import time

import numpy as np
import pandas as pd
import requests

import config
from analyst import grade
from data_sources import SEC_HEADERS
from signals import role_score

FRAMES_DIR = config.DATA_DIR / "sec_frames"


def _window_counts(times: np.ndarray, values: np.ndarray, month_ends, days: int) -> np.ndarray:
    """Sum of `values` with time in [d - days, d) for each month end d (times sorted)."""
    cum = np.concatenate([[0.0], np.cumsum(values)])
    ends = np.searchsorted(times, np.asarray(month_ends, dtype="datetime64[ns]"), side="left")
    starts = np.searchsorted(times, np.asarray(month_ends, dtype="datetime64[ns]")
                             - np.timedelta64(days, "D"), side="left")
    return cum[ends] - cum[starts]


def analyst_features(month_ends, tickers) -> dict[str, pd.DataFrame]:
    out = {k: {} for k in ["an_n_1m", "an_pt_net_1m", "an_pt_chg_1m", "an_grade_net_3m"]}
    for t in tickers:
        f = config.DATA_DIR / "analyst" / f"{t}.csv"
        if not f.exists():
            continue
        a = pd.read_csv(f)
        if a.empty:
            continue
        a["GradeDate"] = pd.to_datetime(a["GradeDate"], utc=True).dt.tz_localize(None)
        a = a.sort_values("GradeDate")
        times = a["GradeDate"].values.astype("datetime64[ns]")
        cur, prior = a["currentPriceTarget"], a["priorPriceTarget"]
        valid = (cur > 0) & (prior > 0)
        chg = np.where(valid, cur / prior.where(prior > 0) - 1, 0.0)
        n = _window_counts(times, np.ones(len(a)), month_ends, 30)
        out["an_n_1m"][t] = n
        out["an_pt_net_1m"][t] = _window_counts(times, np.sign(chg) * valid, month_ends, 30)
        n_pt = _window_counts(times, valid.astype(float).values, month_ends, 30)
        out["an_pt_chg_1m"][t] = np.where(n_pt > 0, _window_counts(times, chg, month_ends, 30)
                                          / np.maximum(n_pt, 1), 0.0)
        gchg = np.sign([grade(x) - grade(y) for x, y in zip(a["ToGrade"], a["FromGrade"])]).astype(float)
        out["an_grade_net_3m"][t] = _window_counts(times, gchg, month_ends, 91)
    return {k: pd.DataFrame(v, index=month_ends) for k, v in out.items()}


def insider_features(month_ends, tickers) -> dict[str, pd.DataFrame]:
    files = sorted(config.DATA_DIR.glob("insider_history_*d.csv"),
                   key=lambda p: int(p.stem.split("_")[-1][:-1]))
    ins = pd.read_csv(files[-1], parse_dates=["filed"])           # the longest history
    ins = ins[ins["ticker"].isin(tickers) & (ins["value_usd"] > 0)]
    ins["day"] = ins["filed"].dt.normalize() + pd.Timedelta(days=1)  # usable from the next day
    out = {k: {} for k in ["ins_n_3m", "ins_value_3m", "ins_exec_3m"]}
    for t, g in ins.sort_values("day").groupby("ticker"):
        times = g["day"].values.astype("datetime64[ns]")
        out["ins_n_3m"][t] = _window_counts(times, np.ones(len(g)), month_ends, 91)
        out["ins_value_3m"][t] = np.log1p(_window_counts(times, g["value_usd"].values, month_ends, 91))
        execs = g["title"].astype(str).map(role_score).ge(1.5).astype(float).values
        out["ins_exec_3m"][t] = (_window_counts(times, execs, month_ends, 91) > 0).astype(float)
    return {k: pd.DataFrame(v, index=month_ends).reindex(columns=tickers).fillna(0.0) for k, v in out.items()}


def _frame(tag: str, period: str) -> pd.DataFrame:
    FRAMES_DIR.mkdir(exist_ok=True)
    f = FRAMES_DIR / f"{tag}_{period}.json"
    if not f.exists():
        r = requests.get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{period}.json",
                         headers=SEC_HEADERS, timeout=60)
        f.write_text(r.text if r.ok else '{"data": []}')
        time.sleep(0.15)  # SEC allows 10 requests/second
    data = json.loads(f.read_text()).get("data", [])
    return pd.DataFrame(data, columns=["cik", "val"]).drop_duplicates("cik").set_index("cik")["val"]


def fundamental_features(month_ends, tickers) -> dict[str, pd.DataFrame]:
    sec = json.loads((config.DATA_DIR / "sec_company_tickers.json").read_text())
    cik_to_ticker = {v["cik_str"]: v["ticker"].upper().replace(".", "-") for v in sec.values()}
    yearly = {}
    first, last = pd.Timestamp(month_ends[0]).year - 2, pd.Timestamp(month_ends[-1]).year
    for y in range(first, last):
        assets = _frame("Assets", f"CY{y}Q4I")
        yearly[y] = pd.DataFrame({
            "assets": assets,
            "liab": _frame("Liabilities", f"CY{y}Q4I"),
            "ni": _frame("NetIncomeLoss", f"CY{y}"),
            "gp": _frame("GrossProfit", f"CY{y}"),
        }).rename(index=cik_to_ticker)
    out = {k: pd.DataFrame(index=month_ends, columns=tickers, dtype=float)
           for k in ["roa", "gross_prof", "asset_growth", "leverage"]}
    for d in month_ends:
        d = pd.Timestamp(d)
        y = d.year - 1 if d.month >= 5 else d.year - 2     # latest year whose 10-K is surely out
        if y not in yearly or y - 1 not in yearly:
            continue
        cur, prev = yearly[y], yearly[y - 1]
        cur = cur[~cur.index.duplicated()].reindex(tickers)
        prev = prev[~prev.index.duplicated()].reindex(tickers)
        out["roa"].loc[d] = (cur["ni"] / cur["assets"]).values
        out["gross_prof"].loc[d] = (cur["gp"] / cur["assets"]).values
        out["asset_growth"].loc[d] = (cur["assets"] / prev["assets"] - 1).values
        out["leverage"].loc[d] = (cur["liab"] / cur["assets"]).values
    return out


GROUPS = {
    "analyst": ["an_n_1m", "an_pt_net_1m", "an_pt_chg_1m", "an_grade_net_3m"],
    "insider": ["ins_n_3m", "ins_value_3m", "ins_exec_3m"],
    "fundamental": ["roa", "gross_prof", "asset_growth", "leverage"],
}


def all_features(month_ends, tickers) -> dict[str, pd.DataFrame]:
    feats = {}
    print("  analyst features...")
    feats.update(analyst_features(month_ends, tickers))
    print("  insider features...")
    feats.update(insider_features(month_ends, tickers))
    print("  fundamental features (SEC)...")
    feats.update(fundamental_features(month_ends, tickers))
    return feats
