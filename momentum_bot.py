"""Monthly top-10 momentum on S&P 500 stocks, traded on Trading 212 (tested in momentum.py).

    python momentum_bot.py              # dry run: shows the ranking and what it would trade
    python momentum_bot.py --execute    # places orders on the account in T212_ENV (demo by default)

On the first run of each month, using closes up to the last trading day of the
previous month: rank today's S&P 500 members by their return from 12 months ago
to 1 month ago, keep holdings that are still in the top 10, sell the rest, and
buy the new names with equal slices (equity / 10). Held winners are not trimmed,
exactly as in the backtest. Safe to run daily: it acts once per month.

The bot manages MOMENTUM_BUDGET and keeps its own books (including how many
shares it owns of each stock) in data/momentum_state.json. It never buys a stock
another bot already holds, so no bot can sell another one's shares.
"""
import argparse
import json
import math
import time
from datetime import date, datetime

import pandas as pd
import yfinance as yf

import backtest as bt
import config
from broker_t212 import Trading212
from momentum import membership

STATE_FILE = config.DATA_DIR / "momentum_state.json"
LOG_FILE = config.DATA_DIR / "momentum_log.csv"


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"positions": {}, "cash": config.MOMENTUM_BUDGET, "decided_month": None}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def log(action: str, ticker: str, qty: float, note: str, executed: bool):
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "action": action,
                         "ticker": ticker, "qty": qty, "note": note, "executed": executed}])
    row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(f"  {'' if executed else '[dry] '}{action:4} {ticker:12} qty={qty:<10} {note}")


def ranking(today: date) -> tuple[pd.DataFrame, pd.Timestamp]:
    """12-1 month momentum of S&P 500 members at the previous month's last close."""
    sp = pd.read_csv(config.DATA_DIR / "sp500.csv")
    tickers = sp["Symbol"].str.replace(".", "-", regex=False).tolist()
    start = pd.Timestamp(today) - pd.Timedelta(days=420)
    prices = bt.load_prices(tickers, start, pd.Timestamp.now() + pd.Timedelta(days=1))
    C = pd.DataFrame({t: d["Close"] for t, d in prices.items()})
    C = C[C.index < pd.Timestamp(today.replace(day=1))]
    C = C.where(membership(C.index, C.columns))
    mom = C.iloc[-22] / C.iloc[-253] - 1     # same as S.shift(21) / S.shift(252) in the backtest
    out = pd.DataFrame({"momentum": mom, "price": C.iloc[-1]}).dropna()
    out = out.join(sp.assign(Symbol=tickers).set_index("Symbol")[["Security"]])
    return out.sort_values("momentum", ascending=False), C.index[-1]


def eur_to_usd() -> float:
    fx = yf.download("EURUSD=X", period="5d", progress=False)["Close"].dropna()
    return float(fx.iloc[-1].squeeze())


def run(execute: bool):
    bot = Trading212()
    state = load_state()
    today = date.today()
    month = today.strftime("%Y-%m")
    print(f"== Momentum bot {'EXECUTING' if execute else 'DRY RUN'} on Trading 212 {bot.env.upper()}, {today} ==")

    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    mine = state["positions"]
    value = sum(positions[t]["walletImpact"]["currentValue"] for t in mine if t in positions)
    print(f"Holding {len(mine)} stocks worth {value:.2f}, bot cash {state['cash']:.2f}")
    if state["decided_month"] == month:
        print("Already rebalanced this month. Nothing to do.")
        return

    rank, asof = ranking(today)
    tmap = bot.us_ticker_map()
    others = set(positions) - set(mine)  # held by another bot or by hand: never touch
    target = []
    for sym, r in rank.iterrows():
        ins = tmap.get(sym.replace("-", "."))
        if ins is None or ins["ticker"] in others:
            continue
        target.append((sym, ins["ticker"], r))
        if len(target) == config.MOMENTUM_POSITIONS:
            break
    print(f"\nTop {config.MOMENTUM_POSITIONS} by 12-1 month momentum at {asof:%Y-%m-%d} close:")
    for sym, t212, r in target:
        print(f"  {sym:6} {str(r['Security'])[:34]:34} {r['momentum']:+7.1%}  {'(held)' if t212 in mine else ''}")
    keep = {t212 for _, t212, _ in target}

    # 1. Sell what dropped out of the top 10 (only this bot's own shares).
    for t212 in [t for t in mine if t not in keep]:
        pos = positions.get(t212)
        if pos is None:
            print(f"  {t212} not in account (unfilled?); forgetting it")
            if execute:
                del mine[t212]
            continue
        qty = min(mine[t212]["qty"], pos["quantityAvailableForTrading"])
        proceeds = pos["walletImpact"]["currentValue"] * qty / pos["quantity"]
        if execute:
            _, qty = bot.market_order_rounded(t212, -qty)
            state["cash"] += proceeds
            del mine[t212]
            save_state(state)
        else:
            state["cash"] += proceeds
        log("SELL", t212, qty, f"left top {config.MOMENTUM_POSITIONS}, ~{proceeds:.2f}", execute)

    # 2. Buy new names with equal slices of the bot's equity.
    new = [(s, t, r) for s, t, r in target if t not in mine]
    if new:
        time.sleep(5)  # account summary allows 1 call / 5 s
        summary = bot.summary()
        held_value = sum(positions[t]["walletImpact"]["currentValue"] for t in mine if t in positions)
        equity = state["cash"] + held_value
        slot = equity / config.MOMENTUM_POSITIONS
        rate = eur_to_usd() if summary["currency"] == "EUR" else 1.0
        live_px = yf.download([s for s, _, _ in new], period="5d", auto_adjust=True,
                                 progress=False)["Close"]
        if isinstance(live_px, pd.Series):
            live_px = live_px.to_frame(new[0][0])
        print(f"\nBot equity {equity:.2f} {summary['currency']}, {slot:.2f} per stock")
        for sym, t212, r in new:
            spend = min(slot, state["cash"], summary["cash"]["availableToTrade"]) * (1 - config.CASH_BUFFER_PCT)
            px = live_px[sym].dropna()
            if spend < 1 or px.empty:
                print(f"  skip {sym}: {'no cash' if spend < 1 else 'no price'}")
                continue
            qty = math.floor(spend * rate / float(px.iloc[-1]) * 1e4) / 1e4
            note = f"momentum {r['momentum']:+.0%}, ~{spend:.2f} @ ${float(px.iloc[-1]):.2f}"
            if execute:
                try:
                    _, qty = bot.market_order_rounded(t212, qty)
                except RuntimeError as e:
                    print(f"  order failed for {t212}: {e}")
                    continue
                mine[t212] = {"symbol": sym, "qty": qty, "entered": today.isoformat()}
                state["cash"] -= spend
                save_state(state)
            else:
                state["cash"] -= spend
            log("BUY", t212, qty, note, execute)

    if execute:
        state["decided_month"] = month
        state["cash"] = round(state["cash"], 2)
        save_state(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="actually place orders")
    ap.add_argument("--i-understand-this-is-real-money", dest="real_money", action="store_true")
    args = ap.parse_args()
    if args.execute and config.T212_ENV == "live" and not args.real_money:
        raise SystemExit("T212_ENV=live: add --i-understand-this-is-real-money to trade real funds.")
    run(args.execute)


if __name__ == "__main__":
    main()
