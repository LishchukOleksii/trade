"""Fetch insider (Form 4) and, optionally, Congress trades into tidy DataFrames.

Every source returns the same columns:
    filed (Timestamp), traded (Timestamp), ticker, who, title, value_usd,
    price, own_change_pct, source
"""
import io
import re
import time

import pandas as pd
import requests

import config

HEADERS = {"User-Agent": "Mozilla/5.0 (insider-bot research)"}
COLUMNS = ["filed", "traded", "ticker", "company", "who", "title",
           "value_usd", "price", "own_change_pct", "source"]


def _money(s) -> float:
    s = re.sub(r"[^\d.\-]", "", str(s))
    return float(s) if s not in ("", "-", ".") else float("nan")


def _own_change(s) -> float:
    s = str(s).strip()
    if s.lower() == "new":
        return 100.0
    if s.startswith(">"):
        return 999.0
    return _money(s)


def fetch_openinsider_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Purchases filed between two dates, fetched month by month
    (a single OpenInsider query is capped at a few thousand rows)."""
    frames = []
    month_starts = pd.date_range(start.normalize().replace(day=1), end, freq="MS")
    for m in month_starts:
        lo, hi = max(m, start), min(m + pd.offsets.MonthEnd(0), end)
        frames.append(fetch_openinsider(pages=5, date_range=(lo, hi)))
        print(f"  {lo:%Y-%m}: {len(frames[-1])} purchases")
        time.sleep(1)
    return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)


def fetch_openinsider(days_back: int = 7, pages: int = 1, rows_per_page: int = 1000,
                      min_value_k: int | None = None, date_range=None) -> pd.DataFrame:
    """Open-market insider purchases filed in the last `days_back` days,
    or within `date_range=(start, end)` if given."""
    if min_value_k is None:
        min_value_k = config.MIN_TRADE_VALUE_USD // 1000
    frames = []
    for page in range(1, pages + 1):
        params = {
            "fd": days_back, "xp": 1, "vl": min_value_k, "sortcol": 0,
            "cnt": rows_per_page, "page": page,
        }
        if date_range:
            params["fd"] = -1
            params["fdr"] = f"{date_range[0]:%m/%d/%Y} - {date_range[1]:%m/%d/%Y}"
        r = requests.get("http://openinsider.com/screener", params=params,
                         headers=HEADERS, timeout=60)
        r.raise_for_status()
        try:
            tables = pd.read_html(io.StringIO(r.text), attrs={"class": "tinytable"})
        except ValueError:  # no table = no more rows
            break
        t = tables[0]
        t.columns = [str(c).replace("\xa0", " ").strip() for c in t.columns]
        frames.append(t)
        if len(t) < rows_per_page:
            break
        time.sleep(1)  # be polite to a free site

    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["Trade Type"].astype(str).str.startswith("P")]

    own_col = next(c for c in raw.columns if c.endswith("Own"))
    df = pd.DataFrame({
        "filed": pd.to_datetime(raw["Filing Date"]),
        "traded": pd.to_datetime(raw["Trade Date"]),
        "ticker": raw["Ticker"].astype(str).str.strip().str.upper(),
        "company": raw["Company Name"].astype(str),
        "who": raw["Insider Name"].astype(str),
        "title": raw["Title"].astype(str),
        "value_usd": raw["Value"].map(_money),
        "price": raw["Price"].map(_money),
        "own_change_pct": raw[own_col].map(_own_change),
        "source": "insider",
    })
    return df.drop_duplicates().reset_index(drop=True)


SEC_HEADERS = {"User-Agent": "insider-bot research script admin@insider-bot.local"}


def fetch_sectors(tickers: list[str]) -> pd.DataFrame:
    """Sector per ticker from SEC EDGAR (free). Cached in data/sectors.csv.

    `sector` is the SEC review office (e.g. "06 Technology", "03 Life Sciences"),
    `industry` the SIC description.
    """
    cache = config.DATA_DIR / "sectors.csv"
    known = pd.read_csv(cache, dtype=str) if cache.exists() else pd.DataFrame(
        columns=["ticker", "sic", "industry", "sector"])
    todo = sorted(set(tickers) - set(known["ticker"]))
    if todo:
        ciks = requests.get("https://www.sec.gov/files/company_tickers.json",
                            headers=SEC_HEADERS, timeout=60).json()
        cik_of = {v["ticker"].upper(): v["cik_str"] for v in ciks.values()}
        rows = []
        for n, t in enumerate(todo, 1):
            row = {"ticker": t, "sic": "", "industry": "", "sector": "Unknown"}
            cik = cik_of.get(t) or cik_of.get(t.replace(".", "-"))
            if cik:
                try:
                    r = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                                     headers=SEC_HEADERS, timeout=30)
                    if r.ok:
                        j = r.json()
                        row.update(sic=j.get("sic", ""), industry=j.get("sicDescription", ""),
                                   sector=j.get("ownerOrg") or "Unknown")
                except requests.RequestException:
                    pass
                time.sleep(0.12)  # SEC allows 10 requests/second
            rows.append(row)
            if n % 250 == 0:
                print(f"  sectors {n}/{len(todo)}")
        known = pd.concat([known, pd.DataFrame(rows)], ignore_index=True)
        known.to_csv(cache, index=False)
    return known


def fetch_quiver_congress(days_back: int = 60) -> pd.DataFrame:
    """Recent Congress purchases from Quiver (needs QUIVER_API_KEY, paid plan)."""
    if not config.QUIVER_API_KEY:
        return pd.DataFrame(columns=COLUMNS)
    r = requests.get(
        "https://api.quiverquant.com/beta/live/congresstrading",
        headers={"Authorization": f"Bearer {config.QUIVER_API_KEY}",
                 "Accept": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    raw = pd.DataFrame(r.json())
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    raw = raw[raw["Transaction"].astype(str).str.lower().str.startswith("purchase")]
    filed_col = "ReportDate" if "ReportDate" in raw else "Filed"
    df = pd.DataFrame({
        "filed": pd.to_datetime(raw[filed_col]),
        "traded": pd.to_datetime(raw["TransactionDate"]),
        "ticker": raw["Ticker"].astype(str).str.upper(),
        "company": "",
        "who": raw.get("Representative", ""),
        "title": raw.get("House", "Congress"),
        "value_usd": pd.to_numeric(raw.get("Amount"), errors="coerce"),
        "price": float("nan"),
        "own_change_pct": float("nan"),
        "source": "congress",
    })
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=days_back)
    return df[df["filed"] >= cutoff].reset_index(drop=True)
