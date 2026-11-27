"""Live scoreboard: each bot's money vs the S&P 500 and Nasdaq-100, in euros.

    python report.py

Run after the US close (runner.py does this automatically on GitHub). Adds or
replaces today's row in data/performance.csv and rewrites data/PERFORMANCE.md,
which GitHub shows as a readable table.

The test runs from START_DATE's close, when each bot held €1,000 (budgets were
raised from €100 on 2026-10-27; that first day is kept in
data/performance_trial_100eur.csv). "Since start" compares each line with its
value on the first row. Benchmarks are the EUR-traded iShares S&P 500 (SXR8)
and NASDAQ 100 (SXRV) ETFs on Xetra, scaled to €1,000 at START_DATE's close, so
currency moves affect bots and benchmarks alike. Read-only: places no orders.
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

import config
from broker_t212 import Trading212

START_DATE = "2026-10-28"
NY = ZoneInfo("America/New_York")
BENCH_START = 1000.0
CSV = config.DATA_DIR / "performance.csv"
MD = config.DATA_DIR / "PERFORMANCE.md"
BENCHMARKS = {"S&P 500 (EUR)": "SXR8.DE", "Nasdaq-100 (EUR)": "SXRV.DE"}


def _state(name: str) -> dict:
    f = config.DATA_DIR / name
    return json.loads(f.read_text()) if f.exists() else {}


def bot_values(positions: dict) -> dict:
    """Current € value of each bot: its own positions plus its own cash."""
    ins = _state("state.json")
    open_pnl = sum(positions[t]["walletImpact"]["currentValue"] - positions[t]["walletImpact"]["totalCost"]
                   for t in ins.get("positions", {}) if t in positions)
    insider = config.BUDGET + ins.get("realized", 0.0) + open_pnl

    tr = _state("trend_state.json")
    held = tr.get("holding")
    trend = tr.get("cash", config.TREND_BUDGET) + (
        positions[held]["walletImpact"]["currentValue"] if held in positions else 0.0)

    mo = _state("momentum_state.json")
    momentum = mo.get("cash", config.MOMENTUM_BUDGET) + sum(
        positions[t]["walletImpact"]["currentValue"] for t in mo.get("positions", {}) if t in positions)

    le = _state("learning_state.json")
    learning = le.get("cash", config.LEARNING_BUDGET) + sum(
        positions[t]["walletImpact"]["currentValue"] if t in positions else i.get("cost", 0.0)
        for t, i in le.get("positions", {}).items())

    out = {"Insider bot": insider, "Trend bot": trend, "Momentum bot": momentum,
           "50/50 momentum + trend": (trend + momentum) / 2}
    if le:  # from the learning bot's first run on
        out["Learning bot"] = learning
    return out


def benchmark_values() -> dict:
    out = {}
    for name, sym in BENCHMARKS.items():
        px = yf.download(sym, start=START_DATE, auto_adjust=True, progress=False)["Close"]
        px = (px.iloc[:, 0] if isinstance(px, pd.DataFrame) else px).dropna()  # works for 1 row too
        out[name] = BENCH_START * float(px.iloc[-1]) / float(px.iloc[0]) if len(px) else float("nan")
    return out


def update():
    # New York date: a delayed cloud run after midnight UTC must not create a Saturday row.
    today = datetime.now(NY).date().isoformat()
    if today < START_DATE:
        print(f"Scoreboard starts at the {START_DATE} close.")
        return
    positions = {p["instrument"]["ticker"]: p for p in Trading212().positions()}
    row = {"date": today, **bot_values(positions), **benchmark_values()}

    df = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    if len(df):
        df = df[df["date"] != row["date"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("date")
    bench = list(BENCHMARKS)
    df = df[[c for c in df.columns if c not in bench] + [c for c in bench if c in df]]  # benchmarks last
    df.round(2).to_csv(CSV, index=False)

    cols = [c for c in df.columns if c != "date"]
    last = df.iloc[-1]
    days = len(df)
    lines = [
        "# Live scoreboard (Trading 212 practice account)",
        "",
        f"Each bot runs with €1,000 of practice money; the test starts at the {START_DATE} close. "
        f"Benchmarks are EUR-traded ETFs scaled to €1,000 at that close. Updated {last['date']} "
        f"after the US close, {days} trading day{'s' if days != 1 else ''} so far "
        f"(the first row is the starting point).",
        "",
        "| | € now | since start |",
        "|---|---|---|",
    ]
    for c in cols:
        start = df[c].dropna()  # a bot added later starts at its own first day
        note = f" (since {df.loc[start.index[0], 'date']})" if len(start) and start.index[0] != df.index[0] else ""
        lines.append(f"| {c} | {last[c]:.2f} | {last[c] / start.iloc[0] - 1:+.2%}{note} |" if len(start)
                     else f"| {c} | – | – |")
    lines += ["", "## Daily history", "",
              "| date | " + " | ".join(cols) + " |",
              "|---|" + "---|" * len(cols)]
    for _, r in df.iloc[::-1].iterrows():
        lines.append(f"| {r['date']} | " + " | ".join("–" if pd.isna(r[c]) else f"{r[c]:.2f}" for c in cols)
                     + " |")
    lines += ["", "A few days or weeks of results say almost nothing about a strategy: the "
              "backtests show these strategies can trail the index for years. Judge them over "
              "many months, and against the benchmark rows, not against zero."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6 + len(cols) + 1]))


if __name__ == "__main__":
    update()
