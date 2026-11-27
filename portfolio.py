"""Readable portfolio page: what each bot holds now and every trade it has made.

    python portfolio.py

Writes data/PORTFOLIO.md, which GitHub shows as tables. Holdings come live
from Trading 212 (read-only); the trade history comes from the bots' own logs
(data/trade_log.csv, trend_log.csv, momentum_log.csv, learning_log.csv), executed orders only.
runner.py refreshes it after every cloud run.
"""
import json
from datetime import datetime, timezone

import pandas as pd

import config
from broker_t212 import Trading212

MD = config.DATA_DIR / "PORTFOLIO.md"
BOTS = [  # name, state file, log file
    ("Momentum bot", "momentum_state.json", "momentum_log.csv"),
    ("Trend bot", "trend_state.json", "trend_log.csv"),
    ("Insider bot", "state.json", "trade_log.csv"),
    ("Learning bot", "learning_state.json", "learning_log.csv"),
]


def _state(name: str) -> dict:
    f = config.DATA_DIR / name
    return json.loads(f.read_text()) if f.exists() else {}


def symbol(t212: str) -> str:
    """'MU_US_EQ' -> 'MU', 'SXRVd_EQ' -> 'SXRV'."""
    base = t212.split("_")[0]
    return base[:-1] if base[-1:].islower() else base


def holdings(bot: str, state: dict, positions: dict) -> tuple[list[dict], float]:
    """Rows for the bot's open positions, and the bot's cash."""
    if bot == "Trend bot":
        held = {state["holding"]: {}} if state.get("holding") else {}
        cash = state.get("cash", 0.0)
    elif bot in ("Momentum bot", "Learning bot"):
        held = state.get("positions", {})
        cash = state.get("cash", config.LEARNING_BUDGET if bot == "Learning bot" else 0.0)
    else:
        held = state.get("positions", {})
        invested = sum(positions[t]["walletImpact"]["totalCost"] for t in held if t in positions)
        cash = config.BUDGET + state.get("realized", 0.0) - invested
    rows = []
    for t212, info in held.items():
        p = positions.get(t212)
        if p is None:
            rows.append({"stock": symbol(t212), "name": "(order not filled yet)", "shares": "", "invested": None,
                         "value": None, "since": info.get("entered", "")})
            continue
        w = p["walletImpact"]
        rows.append({"stock": symbol(t212), "name": p["instrument"].get("name", ""), "shares": p["quantity"],
                     "invested": w["totalCost"], "value": w["currentValue"],
                     "since": info.get("entered", p.get("createdAt", "")[:10])})
    return sorted(rows, key=lambda r: -(r["value"] or 0)), cash


def trades(log_file: str) -> pd.DataFrame:
    f = config.DATA_DIR / log_file
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f)
    df = df[df["executed"].astype(str).str.lower() == "true"].copy()
    df["time"] = pd.to_datetime(df["time"])
    return df


def money(x) -> str:
    return "–" if x is None or pd.isna(x) else f"€{x:,.2f}"


def write():
    positions = {p["instrument"]["ticker"]: p for p in Trading212().positions()}
    lines = ["# Bot portfolios (Trading 212 practice account)", "",
             f"Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Each bot manages €1,000. "
             "Values are live from Trading 212; profit/loss is since each position was bought "
             "(including the 0.15% currency fee on US stocks).", ""]

    summary, sections, history = [], [], []
    for bot, state_file, log_file in BOTS:
        rows, cash = holdings(bot, _state(state_file), positions)
        value = sum(r["value"] or 0 for r in rows) + cash
        invested = sum(r["invested"] or 0 for r in rows)
        pnl = sum((r["value"] or 0) - (r["invested"] or 0) for r in rows)
        summary.append(f"| {bot} | {len(rows)} | {money(invested)} | {money(cash)} | **{money(value)}** | "
                       f"{pnl:+,.2f} € ({pnl / invested:+.1%}) |" if invested else
                       f"| {bot} | 0 | – | {money(cash)} | **{money(value)}** | – |")
        sec = [f"## {bot}", "", "| Stock | Name | Shares | Invested | Value now | Profit/loss | Since |",
               "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["value"] is None:
                sec.append(f"| {r['stock']} | {r['name']} | | | | | {r['since']} |")
                continue
            d = r["value"] - r["invested"]
            sec.append(f"| **{r['stock']}** | {r['name'][:38]} | {r['shares']:g} | {money(r['invested'])} | "
                       f"{money(r['value'])} | {d:+,.2f} € ({d / r['invested']:+.1%}) | {r['since']} |")
        sec.append(f"| *cash* | | | | {money(cash)} | | |")
        sections += sec + [""]
        t = trades(log_file)
        if len(t):
            history.append(t.assign(bot=bot))

    lines += ["## Summary", "", "| Bot | Positions | Invested | Cash | Total value | Open profit/loss |",
              "|---|---|---|---|---|---|", *summary, "", *sections]

    lines += ["## Trade history (newest first)", "",
              "| Date (UTC) | Bot | Action | Stock | Shares | Details |", "|---|---|---|---|---|---|"]
    if history:
        h = pd.concat(history).sort_values("time", ascending=False)
        for r in h.itertuples():
            lines.append(f"| {r.time:%Y-%m-%d %H:%M} | {r.bot} | {'🟢 BUY' if r.action == 'BUY' else '🔴 SELL'} | "
                         f"{symbol(r.ticker)} | {r.qty:g} | {r.note} |")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    write()
