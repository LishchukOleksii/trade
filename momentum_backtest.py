"""Backtest and pre-train the intraday momentum bot on Yahoo's last ~60 days of 5-minute bars.

    python momentum_backtest.py

Replays every 15-minute step of every session with exactly the live bot's rules
(momentum_bot.py features, learning_core.decide with the waiting penalty):
decide on finished bars, fill at the next bar's open, pay SIDE_COST on every
buy and sell, intraday stop-loss on the bars' lows, sell everything in the last
MOMENTUM_FLAT_MINUTES, no buys in the first 30 minutes or the last hour, and
learn from each snapshot once its hour is over. Each day's stocks are chosen
from daily data up to the day before (no look-ahead).

Versions: learning (the live bot), best guess (no exploring), no learning
(starting beliefs only). The bot is flat overnight, so its yardstick is cash
(0%) and, for context, the S&P 500 over the same days.

Yahoo keeps 5-minute bars for only 60 days: this says whether the model finds
anything that beats the costs right now, not how it would do over years.
Writes data/momentum_model.json, which the live bot starts from.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

import bot_engine as be
import config
import learning_core as lc
import market_hours
import momentum_bot as mb

STEP = pd.Timedelta(minutes=15)
VARIANTS = {"learning": config.MOMENTUM_EXPLORE, "best guess": 0.0, "no learning": 0.0}


def build(today=None) -> dict:
    today = today or datetime.now(be.NY).date()
    names = {lc.yahoo(s): s for s in be.sp500_symbols()}
    daily = be.daily_bars(list(names) + ["SPY"], today, period="1y")
    if "SPY" not in daily:
        raise SystemExit("No SPY prices from Yahoo; try again later.")
    # Pool: stocks liquid enough at some point in the last 3 months; each day's pick comes later.
    pool = [y for y, d in daily.items() if y != "SPY" and len(d) > 60
            and (d["Close"] * d["Volume"]).iloc[-63:].mean() >= config.MOMENTUM_MIN_DOLLAR_VOLUME * 0.7]
    print(f"Downloading 60 days of 5-minute bars for {len(pool)} liquid S&P 500 stocks...")
    bars = be.intraday_bars(pool + ["SPY"], interval="5m", period="60d")
    if "SPY" not in bars:
        raise SystemExit("No 5-minute SPY bars from Yahoo; try again later.")
    sessions = sorted({d for d in bars["SPY"].index.normalize() if market_hours.session(d.date())})

    ctx = {"days": [], "bars": bars, "spy": bars["SPY"], "daily_spy": daily["SPY"]}
    for d in sessions[1:]:   # the first day has no earlier session for the volume profile
        info = {}
        for y in pool:
            db = daily.get(y)
            if db is None:
                continue
            db = db[db.index.normalize() < d]
            if len(db) > 22:
                info[names[y]] = mb.day_info(db)
        liquid = {s: i for s, i in info.items() if i["dollar_volume"] >= config.MOMENTUM_MIN_DOLLAR_VOLUME
                  and i["prev_close"] >= config.LEARNING_MIN_PRICE}
        pick = sorted(liquid, key=lambda s: -liquid[s]["vol_20d"])[:config.MOMENTUM_UNIVERSE]
        today_bars, profiles = {}, {}
        for s in pick:
            b = bars.get(lc.yahoo(s))
            if b is None:
                continue
            tb = b[b.index.normalize() == d]
            if len(tb) > 10:
                today_bars[s] = tb
                profiles[s] = mb.volume_profile(b[b.index.normalize() <= d], d)
        open_t, close_t = market_hours.session(d.date())
        ctx["days"].append({"day": d, "info": {s: liquid[s] for s in today_bars}, "bars": today_bars,
                            "profiles": profiles, "open": d + pd.Timedelta(hours=open_t.hour, minutes=open_t.minute),
                            "close": d + pd.Timedelta(hours=close_t.hour, minutes=close_t.minute)})
    print(f"{len(ctx['days'])} sessions, {np.mean([len(x['bars']) for x in ctx['days']]):.0f} stocks a day")
    return ctx


def price_at(b: pd.DataFrame, t: pd.Timestamp) -> float:
    """Open of the bar starting at t, else the last close before t."""
    if t in b.index:
        return float(b.at[t, "Open"])
    before = b[b.index < t]
    return float(before["Close"].iloc[-1]) if len(before) else np.nan


def simulate(ctx: dict, explore: float, learn: bool, seed: int = 0) -> dict:
    model = mb.new_learner()
    cost = lc.SIDE_COST
    stop = config.MOMENTUM_STOP_PCT
    n_pos = config.MOMENTUM_POSITIONS
    cash, pos = 1.0, {}                 # sym -> {"units", "entry", "t_in", "amt", "checked"}
    pending, trades, ics, daily = [], [], [], []

    def close(sym, px, t, why):
        nonlocal cash
        p = pos.pop(sym)
        cash += p["units"] * px * (1 - cost)
        trades.append({"ticker": sym, "entry": p["t_in"], "exit": t, "ret": p["units"] * px * (1 - cost) / p["amt"] - 1,
                       "reason": why})

    for k, day in enumerate(ctx["days"]):
        bars, info, profiles = day["bars"], day["info"], day["profiles"]
        swaps_left = config.MOMENTUM_MAX_SWAPS_PER_DAY
        t = day["open"] + STEP
        while t < day["close"]:
            before_close = (day["close"] - t).total_seconds() / 60
            after_open = (t - day["open"]).total_seconds() / 60
            # 1. Stop-loss on the bars since the last check.
            for s, p in list(pos.items()):
                seen = bars[s][(bars[s].index >= p["checked"]) & (bars[s].index < t)]
                p["checked"] = t
                if len(seen) and seen["Low"].min() <= p["entry"] * (1 - stop):
                    close(s, p["entry"] * (1 - stop), t, "stop")
            # 2. Learn from snapshots whose hour is over.
            if learn:
                while pending and pending[0][0] + mb.HORIZON <= t:
                    t0, X, y = pending.pop(0)
                    model.fade(1)
                    model.learn(X, y, cap=mb.SNAP_CAP, clip=mb.LABEL_CLIP)
            # The same random numbers all day (as live, where the seed is the date).
            w = model.sample(np.random.default_rng([seed, k]), explore)
            # 3. Flat before the close.
            if before_close <= config.MOMENTUM_FLAT_MINUTES:
                for s in list(pos):
                    close(s, price_at(bars[s], t), t, "flat at close")
                break
            # 4. Features on finished bars, prediction, decision; fills at this bar's open.
            rows = {}
            for s, b in bars.items():
                done = b[b.index <= t - mb.BAR]
                if len(done):
                    rows[s] = mb.features_at(done, profiles.get(s, pd.Series(dtype=float)), info[s])
            if not rows:
                t += STEP
                continue
            X = pd.DataFrame.from_dict(rows, orient="index")
            D = mb.inputs(X)
            spy_h = mb.hour_return(ctx["spy"], t)
            y = np.array([mb.hour_return(ctx["bars"][lc.yahoo(s)], t) - spy_h for s in X.index])
            if before_close - config.MOMENTUM_HORIZON_MIN >= config.MOMENTUM_FLAT_MINUTES:
                pending.append((t, D, y))
                best = D @ model.mean()
                ok = np.isfinite(y)
                if ok.sum() >= 10:
                    ics.append((t, pd.Series(best[ok]).rank().corr(pd.Series(y[ok]).rank())))
            pred = dict(zip(X.index, D @ w))
            can_buy = config.MOMENTUM_FIRST_BUY_MINUTES <= after_open and before_close >= config.MOMENTUM_LAST_BUY_MINUTES
            held = {s: (t - p["t_in"]).total_seconds() / 3600 for s, p in pos.items()}
            sells, buys = lc.decide(pred, held, n_pos if can_buy else len(held), cost,
                                    swaps_left=swaps_left if can_buy else 0, min_hold=0.2,
                                    edge=config.MOMENTUM_MIN_EDGE,
                                    penalty=config.MOMENTUM_PENALTY_PER_HOUR, free=0.0, market_drift=0.0)
            for s, _ in sells:
                close(s, price_at(bars[s], t), t, "model")
            equity = cash + sum(p["units"] * price_at(bars[s], t) for s, p in pos.items())
            for s, why in buys:
                px = price_at(bars[s], t)
                slot = equity / n_pos
                if len(pos) >= n_pos or not px > 0 or cash < slot * 0.5:
                    continue
                amt = min(slot, cash)
                cash -= amt
                pos[s] = {"units": amt * (1 - cost) / px, "entry": px, "t_in": t, "amt": amt, "checked": t}
                swaps_left -= int("replaces" in why)
            t += STEP
        for s in list(pos):  # safety: nothing overnight
            close(s, float(bars[s]["Close"].iloc[-1]), day["close"], "flat at close")
        daily.append((day["day"], cash))
    return {"equity": pd.Series(dict(daily)), "trades": pd.DataFrame(trades), "ic": pd.Series(dict(ics)),
            "learner": model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true", help="don't write data/momentum_model.json")
    args = ap.parse_args()
    ctx = build()
    results = {}
    for name, explore in VARIANTS.items():
        t0 = time.time()
        results[name] = simulate(ctx, explore, learn=name != "no learning")
        print(f"  {name}: {time.time() - t0:.0f}s")

    days = [d["day"] for d in ctx["days"]]
    spy = ctx["daily_spy"]["Close"]
    spy = spy[(spy.index.normalize() >= days[0] - pd.Timedelta(days=7)) & (spy.index.normalize() <= days[-1])]
    print(f"\nMomentum bot (intraday, next hour, waiting penalty {config.MOMENTUM_PENALTY_PER_HOUR:.2%}/hour, "
          f"{lc.SIDE_COST:.2%} per buy and per sell), {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d}, {len(days)} sessions")
    print(f"{'':14}{'total':>8}{'days up':>9}{'trades/day':>11}{'avg hold':>10}{'win':>6}{'avg trade':>10}"
          f"{'costs paid':>11}{'IC':>8}{'IC t':>6}")
    for name, r in results.items():
        eq, t, ic = r["equity"], r["trades"], r["ic"].dropna()
        daily_ret = eq.pct_change().fillna(eq.iloc[0] - 1)
        hold = (t["exit"] - t["entry"]).dt.total_seconds().mean() / 60 if len(t) else 0
        ic_t = ic.mean() / ic.std() * np.sqrt(len(ic) / 4) if len(ic) > 8 and ic.std() else np.nan  # /4: overlapping hours
        print(f"{name:14}{eq.iloc[-1] - 1:+8.1%}{(daily_ret > 0).mean():9.0%}{len(t) / len(days):11.1f}"
              f"{hold:8.0f}m{(t['ret'] > 0).mean() if len(t) else 0:6.0%}{t['ret'].mean() if len(t) else 0:+10.2%}"
              f"{2 * lc.SIDE_COST * len(t) / len(days) / config.MOMENTUM_POSITIONS:10.2%}/d"
              f"{ic.mean():+8.3f}{ic_t:6.1f}")
    print(f"{'S&P 500':14}{spy.iloc[-1] / spy.iloc[0] - 1:+8.1%}  (held through the same days, overnight included)")
    print(f"\nA round trip costs {2 * lc.SIDE_COST:.2%}. An hour's prediction has to beat that, so a model that"
          "\nfinds only small effects (IC below ~0.05) will, correctly, trade rarely.")

    final = results["learning"]["learner"]
    w = final.weights()
    print("\nWhat it learned (extra return over the next hour per standard deviation of each feature):")
    for n in mb.FEATURES:
        print(f"  {n:11} {w[n]:+.3%}   (started at {mb.PRIOR.get(n, 0):+.3%})")
    if not args.no_save:
        mb.MODEL_FILE.write_text(json.dumps({"trained_until": f"{days[-1]:%Y-%m-%d}", "model": final.to_dict()},
                                            indent=1))
        print(f"\nSaved the learned model to data/{mb.MODEL_FILE.name}; the live bot starts from it.")


if __name__ == "__main__":
    main()
