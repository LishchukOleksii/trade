"""Trend filter on the Nasdaq-100, traded with EU (UCITS) ETFs on Trading 212.

    python trend_bot.py              # dry run: shows the signal and what it would do
    python trend_bot.py --execute    # places orders on the account in T212_ENV (demo by default)

Rule (Faber 2007, tested in quant.py): on the last trading day of each month,
if the Nasdaq-100 (QQQ) closes above its 200-day average, hold the Nasdaq-100
ETF; otherwise hold the EUR overnight-rate ETF (cash). Nothing happens during
the month. Safe to run every day: it acts once per month, on the first run
after a month ends.

The bot manages TREND_BUDGET of the account and keeps its own books in
data/trend_state.json, separate from the insider bot.
"""
import argparse
import json
import math
import time
from datetime import date, datetime

import pandas as pd
import yfinance as yf

import config
from broker_t212 import Trading212

STATE_FILE = config.DATA_DIR / "trend_state.json"
LOG_FILE = config.DATA_DIR / "trend_log.csv"


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"holding": None, "cash": config.TREND_BUDGET, "decided_month": None}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def log(action: str, ticker: str, qty: float, note: str, executed: bool):
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "action": action,
                         "ticker": ticker, "qty": qty, "note": note, "executed": executed}])
    row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(f"  {'' if executed else '[dry] '}{action:4} {ticker:10} qty={qty:<10} {note}")


def closes(symbol: str, period: str = "2y") -> pd.Series:
    for attempt in range(3):
        s = yf.download(symbol, period=period, auto_adjust=True, progress=False)["Close"].squeeze().dropna()
        if len(s):
            return s
        time.sleep(20)  # usually a Yahoo rate limit
    raise SystemExit(f"No prices for {symbol} from Yahoo; try again later.")


def monthly_signal(today: date) -> tuple[str, pd.Timestamp, float, float]:
    """Decision taken at the last close of the previous month, exactly as in the backtest."""
    px = closes(config.TREND_SIGNAL)
    month_start = pd.Timestamp(today.replace(day=1))
    hist = px[px.index < month_start]
    sma = hist.iloc[-config.TREND_SMA_DAYS:].mean()
    on = hist.iloc[-1] > sma
    target = config.TREND_RISK_ON[0] if on else config.TREND_RISK_OFF[0]
    return target, hist.index[-1], float(hist.iloc[-1]), float(sma)


def wait_until_sold(bot: Trading212, ticker: str, timeout: int = 90) -> dict | None:
    """Poll positions until the sold ETF is gone. Returns None when sold."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(3)
        pos = {p["instrument"]["ticker"]: p for p in bot.positions()}
        if ticker not in pos:
            return None
    return pos.get(ticker)


def run(execute: bool):
    bot = Trading212()
    state = load_state()
    today = date.today()
    month = today.strftime("%Y-%m")
    print(f"== Trend bot {'EXECUTING' if execute else 'DRY RUN'} on Trading 212 {bot.env.upper()}, {today} ==")

    target, decided_on, last, sma = monthly_signal(today)
    yahoo = {config.TREND_RISK_ON[0]: config.TREND_RISK_ON[1], config.TREND_RISK_OFF[0]: config.TREND_RISK_OFF[1]}
    print(f"Signal: {config.TREND_SIGNAL} closed {last:.2f} on {decided_on:%Y-%m-%d}, "
          f"{config.TREND_SMA_DAYS}-day average {sma:.2f} -> "
          f"{'RISK ON (Nasdaq-100)' if target == config.TREND_RISK_ON[0] else 'RISK OFF (cash)'}")

    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    held = state["holding"]
    if held and held in positions:
        v = positions[held]["walletImpact"]["currentValue"]
        print(f"Holding {held}: {positions[held]['quantity']} units, worth {v:.2f}; bot cash {state['cash']:.2f}")
    elif held:
        print(f"Holding {held} (order placed, not visible in positions yet); bot cash {state['cash']:.2f}")
    else:
        print(f"Holding nothing yet; bot cash {state['cash']:.2f}")

    if state["decided_month"] == month and held == target:
        print("Already positioned for this month. Nothing to do.")
        return

    # 1. Sell the old ETF if the signal changed.
    if held and held != target:
        pos = positions.get(held)
        if pos is None:
            print(f"  {held} not in positions yet (unfilled order?); will retry next run")
            return
        qty = pos["quantityAvailableForTrading"]
        value = pos["walletImpact"]["currentValue"]
        log("SELL", held, qty, f"signal changed, ~{value:.2f}", execute)
        if not execute:
            state = {**state, "cash": state["cash"] + value, "holding": None}
        else:
            bot.market_order(held, -qty)
            left = wait_until_sold(bot, held)
            if left is not None:
                print("  sale not filled yet (market closed?); will buy on a later run")
                state.update(holding=held, decided_month=None)
                save_state(state)
                return
            state.update(cash=state["cash"] + value, holding=None)
            save_state(state)

    # 2. Buy the target ETF with the bot's cash.
    if state["holding"] != target:
        price = float(closes(yahoo[target], period="5d").iloc[-1])
        summary = bot.summary()
        spend = min(state["cash"], summary["cash"]["availableToTrade"]) * (1 - config.CASH_BUFFER_PCT)
        qty = math.floor(spend / price * 1e4) / 1e4
        if qty <= 0:
            print(f"  not enough cash to buy {target} ({spend:.2f})")
            return
        note = f"~{spend:.2f} {summary['currency']} @ {price:.2f}"
        if execute:
            _, qty = bot.market_order_rounded(target, qty)
            state.update(holding=target, cash=round(state["cash"] - qty * price, 2))
        log("BUY", target, qty, note, execute)

    if execute:
        state["decided_month"] = month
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
