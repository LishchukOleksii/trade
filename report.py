"""Live scoreboard: each bot's money vs the S&P 500 and Nasdaq-100, in euros.

    python report.py

Run after the US close (runner.py does this automatically on GitHub). Adds or
replaces today's row in data/performance.csv and rewrites data/PERFORMANCE.md,
which GitHub shows as a readable table.

Each bot started with €100 on START_DATE. Benchmarks are the EUR-traded
iShares S&P 500 (SXR8) and NASDAQ 100 (SXRV) ETFs on Xetra, scaled to €100 at
START_DATE's close, so currency moves affect bots and benchmarks alike.
Read-only: places no orders.
"""
import json
from datetime import date

import pandas as pd
import yfinance as yf

import config
from broker_t212 import Trading212

START_DATE = "2026-10-27"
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

    return {"Insider bot": insider, "Trend bot": trend, "Momentum bot": momentum,
            "50/50 momentum + trend": (trend + momentum) / 2}


def benchmark_values() -> dict:
    out = {}
    for name, sym in BENCHMARKS.items():
        px = yf.download(sym, start=START_DATE, auto_adjust=True, progress=False)["Close"]
        px = (px.iloc[:, 0] if isinstance(px, pd.DataFrame) else px).dropna()  # works for 1 row too
        out[name] = 100 * float(px.iloc[-1]) / float(px.iloc[0]) if len(px) else float("nan")
    return out


def update():
    positions = {p["instrument"]["ticker"]: p for p in Trading212().positions()}
    row = {"date": date.today().isoformat(), **bot_values(positions), **benchmark_values()}

    df = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    if len(df):
        df = df[df["date"] != row["date"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("date")
    df.round(2).to_csv(CSV, index=False)

    cols = [c for c in df.columns if c != "date"]
    last = df.iloc[-1]
    days = len(df)
    lines = [
        "# Live scoreboard (Trading 212 practice account)",
        "",
        f"Each bot started with €100 on {START_DATE}. Benchmarks are EUR-traded ETFs "
        f"scaled to €100 at that day's close. Updated {last['date']} after the US close, "
        f"{days} trading day{'s' if days != 1 else ''} so far.",
        "",
        "| | € now | since start |",
        "|---|---|---|",
    ]
    for c in cols:
        lines.append(f"| {c} | {last[c]:.2f} | {last[c] / 100 - 1:+.2%} |")
    lines += ["", "## Daily history", "",
              "| date | " + " | ".join(cols) + " |",
              "|---|" + "---|" * len(cols)]
    for _, r in df.iloc[::-1].iterrows():
        lines.append(f"| {r['date']} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
    lines += ["", "A few days or weeks of results say almost nothing about a strategy: the "
              "backtests show these strategies can trail the index for years. Judge them over "
              "many months, and against the benchmark rows, not against zero."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6 + len(cols) + 1]))


if __name__ == "__main__":
    update()
