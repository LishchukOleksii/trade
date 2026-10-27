"""Turn raw trade rows into one scored signal per (ticker, filing day).

Score components (all additive):
    role       CEO/CFO/President/Chair buys count most, directors less, 10% owners least
    size       bigger dollar buys, on a log scale
    conviction big % increase in the insider's own holding
    cluster    several different insiders buying the same stock in a short window
    congress   bonus when a member of Congress bought the same stock recently
"""
import math

import pandas as pd

import config


def role_score(title: str) -> float:
    t = title.lower()
    if any(k in t for k in ("ceo", "chief executive", "pres", "cob", "chairman")):
        return 2.0
    if any(k in t for k in ("cfo", "chief financial", "coo")):
        return 1.5
    if "dir" in t or "vp" in t or "officer" in t:
        return 1.0
    if "10%" in t:
        return 0.3
    return 0.5


def score_trades(insider: pd.DataFrame, congress: pd.DataFrame | None = None) -> pd.DataFrame:
    df = insider.copy()
    if df.empty:
        return df.assign(score=[])

    name = df["company"].str.lower()
    df = df[~name.apply(lambda n: any(w in n for w in config.EXCLUDE_NAME_WORDS))]
    df = df[(df["price"] >= config.MIN_PRICE_USD) & (df["value_usd"] >= config.MIN_TRADE_VALUE_USD)]
    df = df[df["ticker"].str.fullmatch(r"[A-Z.]{1,6}")]
    if df.empty:
        return df.assign(score=[])

    df["filed_day"] = df["filed"].dt.normalize()

    # One row per ticker per filing day: sum the money, keep the best insider role.
    g = df.groupby(["ticker", "filed_day"])
    sig = g.agg(
        filed=("filed", "max"),
        traded=("traded", "min"),
        company=("company", "first"),
        value_usd=("value_usd", "sum"),
        price=("price", "mean"),
        own_change_pct=("own_change_pct", "max"),
        role=("title", lambda s: max(role_score(t) for t in s)),
        insiders=("who", "nunique"),
        who=("who", lambda s: ", ".join(sorted(set(s))[:3])),
        who_all=("who", lambda s: "|".join(sorted(set(s)))),
    ).reset_index()

    # Cluster = distinct insiders buying the ticker in the trailing window.
    clusters = []
    for _, row in sig.iterrows():
        lo = row["filed_day"] - pd.Timedelta(days=config.CLUSTER_WINDOW_DAYS)
        m = (df["ticker"] == row["ticker"]) & df["filed_day"].between(lo, row["filed_day"])
        clusters.append(df.loc[m, "who"].nunique())
    sig["cluster"] = clusters

    sig["size_pts"] = sig["value_usd"].apply(lambda v: min(3.0, max(0.0, math.log10(v / 25_000)) * 1.5))
    sig["conviction_pts"] = sig["own_change_pct"].fillna(0).clip(0, 100) / 50  # max 2
    sig["cluster_pts"] = (sig["cluster"] - 1).clip(0, 3) * 1.0

    sig["congress_pts"] = 0.0
    if congress is not None and not congress.empty:
        for i, row in sig.iterrows():
            lo = row["filed_day"] - pd.Timedelta(days=60)
            hit = congress[(congress["ticker"] == row["ticker"])
                           & congress["filed"].between(lo, row["filed"])]
            if not hit.empty:
                sig.at[i, "congress_pts"] = 1.5

    sig["score"] = (sig["role"] + sig["size_pts"] + sig["conviction_pts"]
                    + sig["cluster_pts"] + sig["congress_pts"]).round(2)
    return sig.sort_values(["filed_day", "score"], ascending=[True, False]).reset_index(drop=True)
