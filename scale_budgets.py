"""One-off: raise every bot's budget and top up its existing positions to full size.

    python scale_budgets.py --new 1000            # dry run: shows the top-up orders
    python scale_budgets.py --new 1000 --execute  # places them (T212_ENV, demo by default)

Run once, outside market hours or while no bot is running, then set the same
amount for BUDGET, TREND_BUDGET and MOMENTUM_BUDGET in config.py. Each position is topped up
to the size the bot's own rules would give it with the new budget, so the bots
continue exactly as if they had started with that budget:
    trend     one ETF, (1 - cash buffer) of the budget
    momentum  10 stocks, budget / 10 each (minus cash buffer)
    insider   open positions, budget / MAX_POSITIONS each (minus cash buffer)
Kept in the repo as a record of when and how the budgets changed. Written for the
first trend and momentum bots (replaced on 2026-11-27); don't run it on the new ones.
"""
import argparse
import json

import yfinance as yf

import config
from broker_t212 import Trading212

D = config.DATA_DIR


def eur_per(currency: str) -> float:
    """Units of `currency` per 1 EUR (1.0 for EUR)."""
    if currency == "EUR":
        return 1.0
    fx = yf.download(f"EUR{currency}=X", period="5d", progress=False)["Close"].dropna()
    return float(fx.iloc[-1].squeeze())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=float, required=True, help="new budget per bot, e.g. 1000")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    bot = Trading212()
    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    keep = 1 - config.CASH_BUFFER_PCT
    fx_cache = {}

    def top_up(t212: str, target_eur: float) -> tuple[float, float]:
        """Buy enough of t212 to bring it to target_eur. Returns (shares, eur)."""
        p = positions[t212]
        add_eur = target_eur - p["walletImpact"]["currentValue"]
        if add_eur < 1:
            return 0.0, 0.0
        ccy = p["instrument"]["currency"]
        fx_cache.setdefault(ccy, eur_per(ccy))
        qty = add_eur * fx_cache[ccy] / p["currentPrice"]
        if args.execute:
            _, qty = bot.market_order_rounded(t212, qty)
        else:
            qty = round(qty, 4)
        print(f"  {'' if args.execute else '[dry] '}BUY {t212:12} +{qty:<9} ~{add_eur:7.2f} EUR "
              f"(now {p['walletImpact']['currentValue']:.2f} -> {target_eur:.2f})")
        return qty, add_eur

    # Trend bot: one ETF.
    tr = json.loads((D / "trend_state.json").read_text())
    tr["cash"] += args.new - config.TREND_BUDGET
    print(f"Trend bot (+{args.new - config.TREND_BUDGET:.0f} EUR)")
    if tr.get("holding") in positions:
        _, spent = top_up(tr["holding"], args.new * keep)
        tr["cash"] = round(tr["cash"] - spent, 2)

    # Momentum bot: equal slices of its holdings.
    mo = json.loads((D / "momentum_state.json").read_text())
    mo["cash"] += args.new - config.MOMENTUM_BUDGET
    print(f"Momentum bot (+{args.new - config.MOMENTUM_BUDGET:.0f} EUR)")
    for t212, info in mo["positions"].items():
        if t212 in positions:
            qty, spent = top_up(t212, args.new / config.MOMENTUM_POSITIONS * keep)
            info["qty"] = round(info["qty"] + qty, 6)
            mo["cash"] -= spent
    mo["cash"] = round(mo["cash"], 2)

    # Insider bot: its cash is implied by BUDGET, so only open positions need topping up.
    ins = json.loads((D / "state.json").read_text())
    print(f"Insider bot (+{args.new - config.BUDGET:.0f} EUR)")
    for t212, info in ins["positions"].items():
        if t212 in positions:
            _, spent = top_up(t212, args.new / config.MAX_POSITIONS * keep)
            info["cost"] = round(info.get("cost", 0) + spent, 2)

    if args.execute:
        (D / "trend_state.json").write_text(json.dumps(tr, indent=2))
        (D / "momentum_state.json").write_text(json.dumps(mo, indent=2))
        (D / "state.json").write_text(json.dumps(ins, indent=2))
        print(f"\nState saved. Now set BUDGET, TREND_BUDGET and MOMENTUM_BUDGET = {args.new} in config.py.")
    else:
        print(f"\nTrend cash after: {tr['cash']:.2f}, momentum cash after: {mo['cash']:.2f}")


if __name__ == "__main__":
    main()
