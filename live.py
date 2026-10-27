"""Daily run: sell positions that hit an exit rule, then buy today's best new signals.

    python live.py                 # dry run: prints what it WOULD do, places nothing
    python live.py --execute       # places orders on the account in T212_ENV (demo by default)

Only positions the bot opened itself (tracked in data/state.json) are ever sold,
so anything else you hold in the account is left alone.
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
from data_sources import fetch_openinsider, fetch_quiver_congress
from signals import score_trades

STATE_FILE = config.DATA_DIR / "state.json"
LOG_FILE = config.DATA_DIR / "trade_log.csv"


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"positions": {}}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def log(action: str, ticker: str, qty: float, note: str, executed: bool):
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "action": action,
                         "ticker": ticker, "qty": qty, "note": note, "executed": executed}])
    row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(f"  {'' if executed else '[dry] '}{action:4} {ticker:12} qty={qty:<10} {note}")


def last_prices(symbols: list[str]) -> dict[str, float]:
    out = {}
    for attempt in range(3):
        todo = [s for s in symbols if s not in out]
        if not todo:
            break
        px = yf.download(todo, period="5d", auto_adjust=True, progress=False)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame(todo[0])
        out |= {s: float(px[s].dropna().iloc[-1]) for s in todo if s in px and px[s].notna().any()}
        if len(out) < len(symbols):
            time.sleep(20)  # usually a Yahoo rate limit
    return out


def usd_per(currency: str) -> float:
    if currency == "USD":
        return 1.0
    fx = yf.download(f"{currency}USD=X", period="5d", progress=False)["Close"].dropna()
    return float(fx.iloc[-1].squeeze())


def run(execute: bool):
    bot = Trading212()
    state = load_state()
    mode = "EXECUTING" if execute else "DRY RUN"
    print(f"== {mode} on Trading 212 {bot.env.upper()} account, {date.today()} ==")

    # ---- 1. Exits ----------------------------------------------------------
    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    for t212, info in list(state["positions"].items()):
        pos = positions.get(t212)
        if pos is None:
            if (date.today() - date.fromisoformat(info["entered"])).days <= 3:
                print(f"  {t212} order placed {info['entered']}, not filled yet")
            else:  # sold manually or never filled
                print(f"  {t212} no longer in account, forgetting it")
                del state["positions"][t212]
            continue
        change = pos["currentPrice"] / pos["averagePricePaid"] - 1
        held = (date.today() - date.fromisoformat(info["entered"])).days
        reason = None
        if change <= -config.STOP_LOSS_PCT:
            reason = f"stop-loss {change:+.1%}"
        elif config.TAKE_PROFIT_PCT and change >= config.TAKE_PROFIT_PCT:
            reason = f"take-profit {change:+.1%}"
        elif held >= config.HOLD_DAYS:
            reason = f"held {held}d ({change:+.1%})"
        if reason:
            qty = pos["quantityAvailableForTrading"]
            if execute:
                bot.market_order(t212, -qty)
                # Keep the trade's profit/loss, so the budget grows or shrinks with results.
                pnl = pos["walletImpact"]["currentValue"] - pos["walletImpact"]["totalCost"]
                state["realized"] = round(state.get("realized", 0.0) + pnl, 2)
                del state["positions"][t212]
            log("SELL", t212, qty, reason, execute)
        else:
            print(f"  hold {t212:12} {change:+.1%}, day {held}/{config.HOLD_DAYS}")
    if execute:
        save_state(state)

    # ---- 2. New signals ---------------------------------------------------
    insider = fetch_openinsider(days_back=config.MAX_SIGNAL_AGE_DAYS + 14)  # extra days for clusters
    congress = fetch_quiver_congress()
    sig = score_trades(insider, congress)
    fresh_from = pd.Timestamp.now().normalize() - pd.Timedelta(days=config.MAX_SIGNAL_AGE_DAYS)
    sig = sig[(sig["filed"] >= fresh_from) & (sig["score"] >= config.MIN_SCORE)]
    sig = sig.sort_values("score", ascending=False).drop_duplicates("ticker")

    print(f"\n{len(sig)} fresh signals with score >= {config.MIN_SCORE}")
    if not sig.empty:
        print(sig[["ticker", "company", "score", "insiders", "cluster", "value_usd", "who"]]
              .head(10).to_string(index=False))

    free_slots = config.MAX_POSITIONS - len(state["positions"])
    if sig.empty or free_slots <= 0:
        print("\nNothing to buy." if free_slots > 0 else "\nAll position slots are full.")
        return

    # ---- 3. Entries -------------------------------------------------------
    time.sleep(5)  # account summary allows 1 call / 5 s
    summary = bot.summary()
    ccy = summary["currency"]
    cash = summary["cash"]["availableToTrade"] * (1 - config.CASH_BUFFER_PCT)
    equity = summary["totalValue"]
    if config.BUDGET:
        # Pretend the account only holds BUDGET: what the bot's own positions are
        # worth now, plus whatever is left of the budget as cash.
        bot_value = bot_cost = 0.0
        for t, info in state["positions"].items():
            if t in positions:
                bot_value += positions[t]["walletImpact"]["currentValue"]
                bot_cost += positions[t]["walletImpact"]["totalCost"]
            else:  # order not filled yet: count what we sent
                bot_value += info.get("cost", 0.0)
                bot_cost += info.get("cost", 0.0)
        equity = config.BUDGET + state.get("realized", 0.0) - bot_cost + bot_value
        cash = min(cash, max(0.0, equity - bot_value) * (1 - config.CASH_BUFFER_PCT))
    per_position = min(cash / max(free_slots, 1), equity / config.MAX_POSITIONS)
    print(f"\nCash {cash:.2f} {ccy}, ~{per_position:.2f} {ccy} per new position")

    tmap = bot.us_ticker_map()
    held_now = set(positions) | set(state["positions"])
    candidates = [s for s in sig.itertuples() if s.ticker in tmap
                  and tmap[s.ticker]["ticker"] not in held_now][:free_slots]
    skipped = set(sig["ticker"]) - set(tmap)
    if skipped:
        print(f"Not tradable on Trading 212: {', '.join(sorted(skipped))}")

    prices = last_prices([c.ticker for c in candidates])
    rate = usd_per(ccy)
    for c in candidates:
        if c.ticker not in prices:
            print(f"  no price for {c.ticker}, skipping")
            continue
        if cash < per_position or per_position < 1:
            print("  out of cash")
            break
        t212 = tmap[c.ticker]["ticker"]
        qty = math.floor(per_position * rate / prices[c.ticker] * 1e4) / 1e4  # shares, 4 dp
        if qty <= 0:
            continue
        note = f"score {c.score} ~{per_position:.2f} {ccy} @ ${prices[c.ticker]:.2f}"
        if execute:
            try:
                _, qty = bot.market_order_rounded(t212, qty)
            except RuntimeError as e:
                print(f"  order failed for {t212}: {e}")
                continue
            state["positions"][t212] = {"entered": date.today().isoformat(), "symbol": c.ticker,
                                        "score": c.score, "who": c.who,
                                        "cost": round(per_position, 2)}
            save_state(state)
        cash -= per_position
        log("BUY", t212, qty, note, execute)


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
