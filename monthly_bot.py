"""Monthly momentum bot: holds the S&P 500 stocks with the best 12-month return.

    python monthly_bot.py              # dry run: shows the ranking and what it would trade
    python monthly_bot.py --execute    # places orders on the account in T212_ENV (demo by default)

On the first run of each month it ranks the S&P 500 by the return from 12 months
ago to 1 month ago, as of the previous month's last close. Holdings still in the
top MONTHLY_POSITIONS are kept (winners are not trimmed), the rest are sold, and
the new names are bought with equal slices. No stop-loss: in the backtest stops
and trend exits hurt (momentum.py). It is the only strategy here that beat the
S&P 500 on survivorship-free data (quantconnect/README.md), with deeper drops.

Safe to run every 15 minutes: it acts once a month. It never buys a stock another
bot holds. State in data/monthly_state.json, orders in data/monthly_log.csv.
"""
import argparse
from datetime import datetime

import pandas as pd

import bot_engine as be
import config
import learning_core as lc
from broker_t212 import Trading212


def ranking(close: pd.DataFrame, today) -> tuple[pd.Series, pd.Timestamp]:
    """12-1 month momentum at the previous month's last close, best first."""
    C = close[close.index < pd.Timestamp(today).replace(day=1)]
    if len(C) < 253:
        raise RuntimeError("not enough price history")
    return (C.iloc[-22] / C.iloc[-253] - 1).dropna().sort_values(ascending=False), C.index[-1]


def pick(rank: pd.Series, blocked: set, n: int) -> list[str]:
    return [s for s in rank.index if s not in blocked][:n]


def run(execute: bool):
    bot = Trading212()
    books = be.Books("Monthly bot", "monthly_state.json", "monthly_log.csv",
                     config.MONTHLY_BUDGET, config.MONTHLY_POSITIONS)
    state = books.load()
    now = datetime.now(be.NY)
    today = now.date()
    month = f"{today:%Y-%m}"
    print(f"== Monthly bot {'EXECUTING' if execute else 'DRY RUN'} on Trading 212 {bot.env.upper()}, {today} ==")

    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    mine = state["positions"]
    books.forget_unfilled(state, positions, now, execute)
    if execute:
        books.save(state)
    if state.get("decided_month") == month:
        print("Already ranked this month. Nothing to do.")
        return

    names = {lc.yahoo(s): s for s in be.sp500_symbols()}
    bars = be.daily_bars(list(names) + ["SPY"], today)
    if "SPY" not in bars or len(bars) < 0.9 * len(names):
        raise RuntimeError(f"only {len(bars)} of {len(names)} stocks have prices; trying again next run")
    rank, asof = ranking(be.wide(bars, names, "Close", bars["SPY"].index), today)
    tmap = bot.us_ticker_map()
    target = pick(rank, be.blocked_symbols(rank.index, tmap, mine, positions), config.MONTHLY_POSITIONS)
    held = {i["symbol"]: t for t, i in mine.items()}
    print(f"\nTop {len(target)} by 12-1 month return at the {asof:%Y-%m-%d} close:")
    for s in target:
        print(f"  {s:6} {rank[s]:+7.1%}{'  (held)' if s in held else ''}")

    for s, t212 in held.items():
        if s not in target and t212 in positions:
            books.sell(bot, state, t212, positions[t212], f"left the top {config.MONTHLY_POSITIONS}", execute)
    buys = [(s, f"12-month return {rank[s]:+.0%}") for s in target if s not in held]
    if buys:
        books.buy(bot, state, buys, tmap, positions, execute, now)
    if execute:
        state["decided_month"] = month
        books.save(state)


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
