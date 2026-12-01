"""Momentum bot: intraday. Rides the next hour's moves; waiting costs points; flat before the close.

    python momentum_bot.py              # dry run: shows its predictions and what it would trade
    python momentum_bot.py --execute    # places orders on the account in T212_ENV (demo by default)

runner.py calls it every 15 minutes while the US market is open. Each run:
  1. Stop-loss (MOMENTUM_STOP_PCT) on every holding.
  2. In the last MOMENTUM_FLAT_MINUTES before the close: sells everything. It
     never holds overnight.
  3. Once a day: picks its stocks, the MOMENTUM_UNIVERSE most volatile S&P 500
     stocks among those trading at least MOMENTUM_MIN_DOLLAR_VOLUME a day
     (big moves are needed to beat the trading costs).
  4. Downloads 5-minute bars and computes, as of the last finished bar: return
     over the last 15 and 60 minutes, since the open, the overnight gap,
     yesterday's return, distance to today's VWAP, volume vs the usual volume
     by this time of day, position in today's range, break of the first
     30 minutes' high, 1-hour volatility, 20-day momentum and size.
  5. Learns: for every snapshot at least an hour old, it now knows what each
     stock did in that hour (vs the S&P 500) and updates its weights.
  6. Predicts the next hour and decides with the waiting penalty:

        score of a stock it could buy = expected return over the next hour
        score of a stock it holds     = expected return over the next hour
                                        - MOMENTUM_PENALTY_PER_HOUR x hours held

     It buys only when the expected gain beats a round trip's cost (buy +
     sell) + a margin, and swaps a holding for a better stock only when the
     difference beats the cost of switching. No buys in the first 30 minutes
     or the last hour.

The older version of this bot (monthly 12-month momentum) is sold on the first
run; its books carry over. State in data/momentum_state.json, orders in
data/momentum_log.csv, snapshots not yet learned from in
data/momentum_observations.csv, pre-trained model in data/momentum_model.json
(momentum_backtest.py).
"""
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import bot_engine as be
import config
import learning_core as lc
import market_hours
from broker_t212 import Trading212

FEATURES = ["r_15m", "r_60m", "r_open", "gap", "r_prev_day", "vwap_gap", "rel_volume",
            "range_pos", "or_break", "vol_60m", "mom_20d", "size"]
# Features enter as z-scores (standard deviations from the day's average, capped at 3), so
# the size of a move counts. Starting beliefs = extra return over the next hour per standard
# deviation: tiny on purpose, from intraday-momentum and opening-range-breakout studies.
# Learning (or momentum_backtest.py) replaces them.
PRIOR = {"r_60m": 0.0005, "or_break": 0.0003, "rel_volume": 0.0002, "vwap_gap": 0.0002, "r_15m": -0.0002}
BAR = pd.Timedelta(minutes=5)
HORIZON = pd.Timedelta(minutes=config.MOMENTUM_HORIZON_MIN)
MODEL_FILE = config.DATA_DIR / "momentum_model.json"
OBS_FILE = config.DATA_DIR / "momentum_observations.csv"
NOISE = 0.008          # typical size of a stock's next-hour move vs the market
SNAP_CAP = 5.0         # overlapping 1-hour windows every 15 minutes: one snapshot = ~5 lessons
LABEL_CLIP = 0.05


def new_learner() -> lc.Learner:
    return lc.Learner(features=FEATURES, prior=PRIOR, noise=NOISE, half_life=config.MOMENTUM_HALF_LIFE_RUNS,
                      feature_var=1.0)


def inputs(X: pd.DataFrame) -> np.ndarray:
    """Model input for a snapshot: intercept + z-scored features."""
    return lc.design(lc.zscore_features(X, FEATURES), FEATURES)


# =============================================================================
# Features
# =============================================================================
def day_info(daily: pd.DataFrame) -> dict:
    """What the intraday features need from the daily bars (completed sessions only)."""
    c = daily["Close"]
    dollar = (c * daily["Volume"]).iloc[-20:].mean()
    return {"prev_close": float(c.iloc[-1]),
            "r_prev_day": float(c.iloc[-1] / c.iloc[-2] - 1) if len(c) > 1 else np.nan,
            "mom_20d": float(c.iloc[-1] / c.iloc[-21] - 1) if len(c) > 21 else np.nan,
            "size": float(np.log10(dollar)) if dollar > 0 else np.nan,
            "vol_20d": float(c.pct_change().iloc[-20:].std()),
            "dollar_volume": float(dollar)}


def volume_profile(bars: pd.DataFrame, day) -> pd.Series:
    """Average cumulative volume by time of day over the previous (up to 4) sessions."""
    prev = bars[bars.index.normalize() < pd.Timestamp(day)]
    if prev.empty:
        return pd.Series(dtype=float)
    days = sorted(set(prev.index.normalize()))[-4:]
    prev = prev[prev.index.normalize().isin(days)]
    cum = prev["Volume"].groupby(prev.index.normalize()).cumsum()
    return cum.groupby(prev.index.time).mean()


def features_at(today: pd.DataFrame, profile: pd.Series, info: dict) -> dict:
    """Features from today's finished 5-minute bars (oldest first)."""
    c = today["Close"]
    now = float(c.iloc[-1])
    first_open = float(today["Open"].iloc[0])
    n = len(today)
    ref15 = float(c.iloc[-4]) if n >= 4 else first_open
    ref60 = float(c.iloc[-13]) if n >= 13 else first_open
    vol = today["Volume"]
    typical = (today["High"] + today["Low"] + today["Close"]) / 3
    vwap = float((typical * vol).sum() / vol.sum()) if vol.sum() > 0 else np.nan
    lo, hi = float(today["Low"].min()), float(today["High"].max())
    usual = profile.get(today.index[-1].time(), np.nan) if len(profile) else np.nan
    rets = c.pct_change().iloc[-12:]
    return {
        "r_15m": now / ref15 - 1,
        "r_60m": now / ref60 - 1,
        "r_open": now / first_open - 1,
        "gap": first_open / info["prev_close"] - 1 if info.get("prev_close") else np.nan,
        "r_prev_day": info.get("r_prev_day", np.nan),
        "vwap_gap": now / vwap - 1 if vwap == vwap else np.nan,
        "rel_volume": float(vol.sum()) / usual if usual and usual == usual else np.nan,
        "range_pos": (now - lo) / (hi - lo) if hi > lo else 0.5,
        "or_break": now / float(today["High"].iloc[:6].max()) - 1 if n > 6 else np.nan,
        "vol_60m": float(rets.std()) if rets.count() >= 3 else np.nan,
        "mom_20d": info.get("mom_20d", np.nan),
        "size": info.get("size", np.nan),
        "price": now,
    }


def snapshot(bars: dict, universe: dict, t_end: pd.Timestamp) -> pd.DataFrame:
    """Features of every stock as of t_end (bars that started before t_end - 5 min are finished)."""
    rows = {}
    for sym, info in universe.items():
        b = bars.get(lc.yahoo(sym))
        if b is None:
            continue
        b = b[b.index <= t_end - BAR]
        today = b[b.index.normalize() == t_end.normalize()]
        if today.empty:
            continue
        rows[sym] = features_at(today, volume_profile(b, t_end.normalize()), info)
    return pd.DataFrame.from_dict(rows, orient="index")


def hour_return(b: pd.DataFrame, start: pd.Timestamp) -> float:
    """Open of the bar starting at `start` -> close of the bar ending HORIZON later."""
    try:
        entry = b["Open"].loc[start]
        exit_ = b["Close"].loc[start + HORIZON - BAR]
        return float(exit_ / entry - 1)
    except KeyError:
        return np.nan


def choose_universe(today, held: list[str]) -> dict:
    """The most volatile very liquid S&P 500 stocks (plus holdings), with their daily info."""
    names = {lc.yahoo(s): s for s in set(be.sp500_symbols()) | set(held)}
    bars = be.daily_bars(list(names), today)
    info = {names[y]: day_info(d) for y, d in bars.items() if len(d) > 22}
    liquid = {s: i for s, i in info.items() if i["dollar_volume"] >= config.MOMENTUM_MIN_DOLLAR_VOLUME
              and i["prev_close"] >= config.LEARNING_MIN_PRICE}
    pick = sorted(liquid, key=lambda s: -liquid[s]["vol_20d"])[:config.MOMENTUM_UNIVERSE]
    return {s: info[s] for s in set(pick) | {h for h in held if h in info}}


# =============================================================================
# Learning
# =============================================================================
def learn_intraday(obs: pd.DataFrame, model: lc.Learner, state: dict, bars: dict, t_end) -> pd.DataFrame:
    """Learn from snapshots whose hour is over; return the ones still waiting."""
    if obs.empty or "SPY" not in bars:
        return obs
    obs = obs.copy()
    obs["time"] = pd.to_datetime(obs["time"])
    ready = sorted(pd.Timestamp(t) for t in obs["time"].unique() if pd.Timestamp(t) + HORIZON <= t_end)
    spy = bars["SPY"]
    for t in ready:
        snap = obs[obs["time"] == t].drop_duplicates("ticker", keep="last").set_index("ticker")
        spy_ret = hour_return(spy, t)
        y = np.array([hour_return(bars[lc.yahoo(s)], t) - spy_ret if lc.yahoo(s) in bars else np.nan
                      for s in snap.index])
        model.fade(1)
        model.learn(inputs(snap), y, cap=SNAP_CAP, clip=LABEL_CLIP)
        state["learned_through"] = f"{t:%Y-%m-%d %H:%M}"
        if np.isfinite(y).any():
            print(f"  learned from {np.isfinite(y).sum()} stocks seen at {t:%H:%M} "
                  f"(average {np.nanmean(y):+.2%} vs S&P 500 over the hour)")
    # Snapshots from earlier days that could not be labelled are dropped too.
    keep = (obs["time"] + HORIZON > t_end) & (obs["time"].dt.normalize() == t_end.normalize())
    return obs[keep].assign(time=lambda d: d["time"].dt.strftime("%Y-%m-%d %H:%M")).reset_index(drop=True)


def load_obs() -> pd.DataFrame:
    return pd.read_csv(OBS_FILE, dtype={"ticker": str}) if OBS_FILE.exists() else pd.DataFrame(
        columns=["time", "ticker"] + FEATURES)


def legacy(old: dict) -> dict:
    """The old momentum bot held up to 10 stocks with known share counts."""
    return {t: {"qty": i.get("qty")} for t, i in old.get("positions", {}).items()}


# =============================================================================
# The run
# =============================================================================
def run(execute: bool):
    bot = Trading212()
    books = be.Books("Momentum bot", "momentum_state.json", "momentum_log.csv",
                     config.MOMENTUM_BUDGET, config.MOMENTUM_POSITIONS)
    state = books.load(legacy)
    now = datetime.now(be.NY)
    today = now.date()
    print(f"== Momentum bot {'EXECUTING' if execute else 'DRY RUN'} on Trading 212 {bot.env.upper()}, "
          f"{now:%Y-%m-%d %H:%M} New York ==")
    hours = market_hours.session(today)
    if not hours:
        print("US market closed today.")
        return
    open_at = datetime.combine(today, hours[0], be.NY)
    close_at = datetime.combine(today, hours[1], be.NY)
    after_open = (now - open_at).total_seconds() / 60
    before_close = (close_at - now).total_seconds() / 60

    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    mine = state["positions"]
    books.sell_legacy(bot, state, positions, execute)
    books.forget_unfilled(state, positions, now, execute, grace_days=1)
    books.stops(bot, state, positions, config.MOMENTUM_STOP_PCT, execute)
    flat = before_close <= config.MOMENTUM_FLAT_MINUTES
    if flat:
        for t212 in list(mine):
            if t212 in positions:
                books.sell(bot, state, t212, positions[t212], "flat before the close", execute)
        print("Last minutes of the session: holding nothing overnight (still learning).")
    if execute:
        books.save(state)
    if now < open_at:
        return
    if state["legacy"] and not flat:
        print("Waiting for the old positions to be sold before buying anything new.")
        return

    model = be.load_model(state, MODEL_FILE, FEATURES, PRIOR, noise=NOISE,
                          half_life=config.MOMENTUM_HALF_LIFE_RUNS, feature_var=1.0)
    held_syms = [i["symbol"] for i in mine.values()]
    if state.get("day") != today.isoformat() or not state.get("universe"):
        state["universe"] = choose_universe(today, held_syms)
        state.update(day=today.isoformat(), swaps_left=config.MOMENTUM_MAX_SWAPS_PER_DAY)
        print(f"Today's stocks: {len(state['universe'])} most volatile liquid S&P 500 names")
    universe = dict(state["universe"])
    for s in held_syms:
        universe.setdefault(s, {})

    bars = be.intraday_bars([lc.yahoo(s) for s in universe] + ["SPY"])
    t_end = pd.Timestamp(now.replace(tzinfo=None)).floor("5min")
    obs = learn_intraday(load_obs(), model, state, bars, t_end)
    if flat:
        if execute:
            state["model"] = model.to_dict()
            books.save(state)
            obs.to_csv(OBS_FILE, index=False, float_format="%.6g")
        return
    X = snapshot(bars, universe, t_end)
    if X.empty:
        print("No intraday prices yet.")
        return
    if before_close - config.MOMENTUM_HORIZON_MIN >= config.MOMENTUM_FLAT_MINUTES:
        # keep for learning: its hour is over by the last run of the day
        obs = pd.concat([obs, X[FEATURES].reset_index(names="ticker").assign(time=f"{t_end:%Y-%m-%d %H:%M}")],
                        ignore_index=True)

    w = model.sample(lc.day_rng(today), config.MOMENTUM_EXPLORE)
    pred = pd.Series(inputs(X) @ w, index=X.index).sort_values(ascending=False)
    tmap = bot.us_ticker_map()
    blocked = be.blocked_symbols(pred.index, tmap, mine, positions)
    by_symbol = {i["symbol"]: t for t, i in mine.items()}
    held = {i["symbol"]: (now - datetime.fromisoformat(i["entered"])).total_seconds() / 3600 for i in mine.values()}

    can_buy = config.MOMENTUM_FIRST_BUY_MINUTES <= after_open and before_close >= config.MOMENTUM_LAST_BUY_MINUTES
    print(f"\n{len(pred)} stocks at {t_end:%H:%M}. Best expected next hour vs S&P 500"
          f"{'' if can_buy else ' (not buying now: too close to the open or the close)'}:")
    for s, p in pred.head(5).items():
        print(f"  {s:6} {p:+.2%}{'  (not available)' if s in blocked else ''}")
    for s, h in held.items():
        if s in pred.index:
            print(f"  held {s:6} {pred[s]:+.2%}, {h:.1f} h, waiting penalty {config.MOMENTUM_PENALTY_PER_HOUR * h:.2%}")

    sells, buys = lc.decide(pred.to_dict(), held, config.MOMENTUM_POSITIONS if can_buy else len(held),
                            swaps_left=state.get("swaps_left", 0) if can_buy else 0, blocked=blocked,
                            edge=config.MOMENTUM_MIN_EDGE, min_hold=0.2,
                            penalty=config.MOMENTUM_PENALTY_PER_HOUR, free=0.0, market_drift=0.0)
    for sym, why in sells:
        t212 = by_symbol.get(sym)
        if t212 in positions:
            books.sell(bot, state, t212, positions[t212], why, execute)
    if buys:
        books.buy(bot, state, buys, tmap, positions, execute, now)
    if not sells and not buys:
        print("\nNothing worth the trading costs right now.")
    if execute:
        state["swaps_left"] = max(0, state.get("swaps_left", 0) - sum("replaces" in why for _, why in buys))
        state.update(model=model.to_dict(), cash=round(state["cash"], 2))
        books.save(state)
        obs.to_csv(OBS_FILE, index=False, float_format="%.6g")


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
