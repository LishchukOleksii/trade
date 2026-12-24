"""Learning bot: insider + momentum stocks, swapped whenever something better comes along.

    python learning_bot.py              # dry run: shows its predictions and what it would trade
    python learning_bot.py --execute    # places orders on the account in T212_ENV (demo by default)

runner.py calls it every 15 minutes while the US market is open. Each run:
  1. Stop-loss: sells a holding that is LEARNING_STOP_PCT below its buy price.
  2. Once a day (first run after the open): learns from what happened to every
     stock it looked at LEARNING_HORIZON_DAYS trading days ago, then takes
     today's snapshot of candidates (stocks insiders bought in the last
     LEARNING_UNIVERSE_DAYS, plus its holdings) with features as of the last close.
  3. Every run: checks OpenInsider for new filings and adds new candidates.
  4. Predicts each stock's return over the next week minus the S&P 500, using
     today's random draw of weights (one draw per day, so runs don't flip-flop).
  5. Sells holdings expected to lose money, fills free slots, and swaps the
     weakest holding for a better stock when the expected gain beats the cost
     of switching (learning_core.decide, the same rule as in the backtest).

Own books: data/learning_state.json (cash, positions with share counts, the
model), data/learning_observations.csv (what it looked at, and the outcome once
known), data/learning_log.csv (orders). Starts from data/learning_model.json if
learning_backtest.py has written one, otherwise from the starting beliefs in
learning_core.PRIOR. It never buys or sells a stock another bot holds.
"""
import argparse
import json
import math
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

import config
import learning_core as lc
from broker_t212 import Trading212
from data_sources import fetch_openinsider
from signals import score_trades

NY = ZoneInfo("America/New_York")
STATE_FILE = config.DATA_DIR / "learning_state.json"
LOG_FILE = config.DATA_DIR / "learning_log.csv"
OBS_FILE = config.DATA_DIR / "learning_observations.csv"
MODEL_FILE = config.DATA_DIR / "learning_model.json"
N_POS = config.LEARNING_POSITIONS
KEEP_OBS_DAYS = 120          # observations older than this (and already learned from) are dropped
OBS_COLS = ["asof", "ticker"] + lc.FEATURES + ["close", "dollar_volume", "label", "learned"]


# --- Books ---------------------------------------------------------------------
def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"positions": {}, "cash": config.LEARNING_BUDGET, "day": None,
            "swaps_left": config.LEARNING_MAX_SWAPS_PER_DAY, "learned_through": None, "model": None}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=1))


def load_obs() -> pd.DataFrame:
    if not OBS_FILE.exists():
        return pd.DataFrame(columns=OBS_COLS)
    df = pd.read_csv(OBS_FILE, dtype={"ticker": str})
    df["learned"] = df["learned"].astype(str).str.lower() == "true"
    return df


def save_obs(df: pd.DataFrame):
    df[OBS_COLS].to_csv(OBS_FILE, index=False, float_format="%.6g")


def load_model(state: dict) -> lc.Learner:
    try:
        if state.get("model"):
            return lc.Learner.from_dict(state["model"])
        if MODEL_FILE.exists():
            saved = json.loads(MODEL_FILE.read_text())
            print(f"Starting from the pre-trained model (history up to {saved.get('trained_until')})")
            return lc.Learner.from_dict(saved["model"])
    except ValueError as e:
        print(f"Saved model not usable ({e}); starting from the built-in beliefs")
    print("Starting from the built-in starting beliefs (run learning_backtest.py to pre-train)")
    return lc.Learner()


def log(action: str, ticker: str, qty: float, note: str, executed: bool):
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "action": action,
                         "ticker": ticker, "qty": qty, "note": note, "executed": executed}])
    row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(f"  {'' if executed else '[dry] '}{action:4} {ticker:12} qty={qty:<10} {note}")


# --- Market data -----------------------------------------------------------------
def download_bars(symbols: list[str], today: date, period: str = "9mo") -> dict[str, pd.DataFrame]:
    """Daily OHLCV from Yahoo for completed sessions only (today's unfinished bar is dropped,
    so live features match the backtest's close-of-day features)."""
    out, todo = {}, sorted(set(symbols))
    for attempt in range(3):
        for n in range(0, len(todo), 80):
            chunk = todo[n:n + 80]
            raw = yf.download(chunk, period=period, auto_adjust=True, group_by="ticker",
                              progress=False, threads=True)
            for s in chunk:
                try:
                    d = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                except KeyError:
                    continue
                d = d[d.index.normalize() < pd.Timestamp(today)]
                if len(d) > 5:
                    out[s] = d
        todo = [s for s in todo if s not in out]
        if not todo or attempt == 2 or len(out) > 0.8 * len(symbols):
            break
        time.sleep(20)  # usually a Yahoo rate limit
    return out


def last_price(symbol: str) -> float | None:
    px = yf.download(symbol, period="5d", auto_adjust=True, progress=False)["Close"]
    px = (px.iloc[:, 0] if isinstance(px, pd.DataFrame) else px).dropna()
    return float(px.iloc[-1]) if len(px) else None


def usd_per(currency: str) -> float:
    if currency == "USD":
        return 1.0
    return last_price(f"{currency}USD=X")


# --- Learning --------------------------------------------------------------------
def learn(obs: pd.DataFrame, model: lc.Learner, state: dict, today: date) -> pd.DataFrame:
    """Fill in outcomes for snapshots at least HORIZON sessions old and learn from them."""
    pending = obs[~obs["learned"]]
    if pending.empty:
        return obs
    syms = sorted({lc.yahoo(t) for t in pending["ticker"]}) + ["SPY"]
    bars = download_bars(syms, today)
    if "SPY" not in bars:
        print("No SPY prices from Yahoo; learning postponed")
        return obs
    sessions = bars["SPY"].index.normalize()
    last_learned = state.get("learned_through")
    for asof in sorted(pending["asof"].unique()):
        i = sessions.searchsorted(pd.Timestamp(asof))
        if i >= len(sessions) or sessions[i] != pd.Timestamp(asof) or i + lc.HORIZON >= len(sessions):
            continue  # outcome not known yet (or an unknown date)
        d_in, d_out = sessions[i + 1], sessions[i + lc.HORIZON]
        spy = bars["SPY"]
        spy_ret = spy["Close"].iloc[i + lc.HORIZON] / spy["Open"].iloc[i + 1] - 1
        rows = obs.index[(obs["asof"] == asof) & ~obs["learned"]]
        labels = []
        for t in obs.loc[rows, "ticker"]:
            b = bars.get(lc.yahoo(t))
            try:
                labels.append(float(b.loc[b.index.normalize() == d_out, "Close"].iloc[0]
                                     / b.loc[b.index.normalize() == d_in, "Open"].iloc[0] - 1 - spy_ret))
            except (AttributeError, IndexError, ZeroDivisionError):
                labels.append(np.nan)
        obs.loc[rows, "label"] = labels
        snap = obs.loc[obs["asof"] == asof].set_index("ticker")
        R = lc.rank_features(snap)
        gap = 1
        if last_learned:
            j = sessions.searchsorted(pd.Timestamp(last_learned))
            gap = max(1, i - j)
        model.fade(gap)
        model.learn(lc.design(R), snap["label"].to_numpy(dtype=float))
        obs.loc[obs["asof"] == asof, "learned"] = True
        last_learned = asof
        print(f"  learned from {len(rows)} stocks seen on {asof} "
              f"({np.isfinite(labels).sum()} with outcomes, average {np.nanmean(labels):+.2%} vs S&P 500)")
    state["learned_through"] = last_learned
    cutoff = (pd.Timestamp(today) - pd.Timedelta(days=KEEP_OBS_DAYS)).strftime("%Y-%m-%d")
    return obs[~(obs["learned"] & (obs["asof"] < cutoff))].reset_index(drop=True)


def snapshot(sig: pd.DataFrame, today: date, held: list[str], tickers: list[str] | None = None) -> pd.DataFrame:
    """Raw features of the candidates (or just `tickers`) as of the last completed session."""
    ins = lc.insider_rows(sig, pd.Timestamp(today))
    if tickers is not None:
        ins = ins.reindex([t for t in tickers if t in ins.index])
        held = []
    names = sorted(set(ins.index) | set(held))
    if not names:
        return pd.DataFrame(columns=OBS_COLS)
    bars = download_bars([lc.yahoo(t) for t in names] + ["SPY"], today)
    if "SPY" not in bars:
        raise RuntimeError("no SPY prices from Yahoo")
    sessions = bars["SPY"].index
    C = pd.DataFrame({t: bars[lc.yahoo(t)]["Close"] for t in names if lc.yahoo(t) in bars}).reindex(sessions)
    V = pd.DataFrame({t: bars[lc.yahoo(t)]["Volume"] for t in names if lc.yahoo(t) in bars}).reindex(sessions)
    asof = sessions[-1]
    rows = lc.price_rows(lc.price_panel(C, V), asof, names)
    U = lc.universe(ins, rows, held=held)
    return U.reset_index(names="ticker").assign(asof=f"{asof:%Y-%m-%d}", label=np.nan, learned=False)


def insider_signals(days_back: int) -> pd.DataFrame:
    raw = fetch_openinsider(days_back=days_back, pages=3)
    return score_trades(raw)


# --- The run -----------------------------------------------------------------------
def run(execute: bool):
    bot = Trading212()
    state = load_state()
    today = datetime.now(NY).date()
    print(f"== Learning bot {'EXECUTING' if execute else 'DRY RUN'} on Trading 212 {bot.env.upper()}, {today} ==")

    positions = {p["instrument"]["ticker"]: p for p in bot.positions()}
    mine = state["positions"]
    others = set(positions) - set(mine)   # held by another bot or by hand: never touch

    # 1. Unfilled orders and the stop-loss (needs only the broker, so it runs even if data sources fail).
    for t212, info in list(mine.items()):
        if t212 in positions:
            continue
        if np.busday_count(info["entered"], today) <= 2:
            print(f"  {t212} order placed {info['entered']}, not filled yet")
        else:
            print(f"  {t212} no longer in the account (never filled or sold by hand); forgetting it")
            if execute:
                state["cash"] += info.get("cost", 0.0)
                del mine[t212]
    for t212, info in list(mine.items()):
        pos = positions.get(t212)
        if pos is None:
            continue
        change = pos["currentPrice"] / pos["averagePricePaid"] - 1
        if change <= -config.LEARNING_STOP_PCT:
            sell(bot, state, t212, pos, f"stop-loss {change:+.1%}", execute)
    if execute:
        save_state(state)

    # 2. Once a day: learn from outcomes, then today's snapshot of candidates.
    model = load_model(state)
    obs = load_obs()
    new_day = state.get("day") != today.isoformat()
    sig = insider_signals(lc.UNIVERSE_DAYS + 14 if new_day else 3)
    held_syms = [info["symbol"] for info in mine.values()]
    if new_day:
        print("First run today: learning from past outcomes")
        obs = learn(obs, model, state, today)
        snap = snapshot(sig, today, held_syms)
        obs = pd.concat([obs[obs["asof"] != snap["asof"].iloc[0]] if len(snap) else obs, snap],
                        ignore_index=True)
        state.update(day=today.isoformat(), swaps_left=config.LEARNING_MAX_SWAPS_PER_DAY, checked=[])
    elif len(obs):
        asof = obs["asof"].max()
        known = set(obs.loc[obs["asof"] == asof, "ticker"]) | set(state.get("checked", []))
        fresh = sorted(set(sig["ticker"]) - known) if len(sig) else []
        if fresh:
            add = snapshot(sig, today, [], tickers=fresh)
            add = add[add["asof"] == asof]
            state["checked"] = sorted(set(state.get("checked", [])) | set(fresh))  # don't re-download rejects
            if len(add):
                print(f"New insider filings today: {', '.join(add['ticker'])}")
                obs = pd.concat([obs, add], ignore_index=True)
    if execute:
        state["model"] = model.to_dict()
        save_state(state)
        save_obs(obs)
    if obs.empty:
        print("No candidates yet.")
        return

    # 3. Predict.
    asof = obs["asof"].max()
    snap = obs[obs["asof"] == asof].drop_duplicates("ticker", keep="last").set_index("ticker")
    R = lc.rank_features(snap)
    w = model.sample(lc.day_rng(today), config.LEARNING_EXPLORE) if config.LEARNING_USE_LEARNED else model.w0
    pred = pd.Series(lc.design(R) @ w, index=R.index).sort_values(ascending=False)

    tmap = bot.us_ticker_map()
    blocked = {s for s in pred.index if s not in tmap or tmap[s]["ticker"] in others}
    by_symbol = {info["symbol"]: t212 for t212, info in mine.items()}
    held_days = {info["symbol"]: int(np.busday_count(info["entered"], today)) for info in mine.values()}
    print(f"\n{len(pred)} candidates (features as of {asof} close). Best expected over "
          f"{lc.HORIZON} days vs S&P 500:")
    for s, p in pred.head(8).items():
        print(f"  {s:6} {p:+.2%}  {'(held)' if s in by_symbol else '(not on T212)' if s not in tmap else ''}")
    for s in by_symbol:
        if s in pred.index and s not in pred.head(8).index:
            print(f"  {s:6} {pred[s]:+.2%}  (held)")

    # 4. Decide: the same rule as the backtest.
    sells, buys = lc.decide(pred.to_dict(), held_days, N_POS, swaps_left=state.get("swaps_left", 0),
                            blocked=blocked, penalty=config.LEARNING_PENALTY_PER_DAY,
                            free=config.LEARNING_FREE_DAYS, penalty_to_cash=False)
    if not sells and not buys:
        print("\nNothing worth the trading costs right now.")
        return
    positions = {p["instrument"]["ticker"]: p for p in bot.positions()} if sells else positions
    for sym, why in sells:
        t212 = by_symbol.get(sym)
        if t212 in positions:
            sell(bot, state, t212, positions[t212], why, execute)
    if buys:
        buy_all(bot, state, buys, tmap, positions, execute)
    if execute:
        state["swaps_left"] = max(0, state.get("swaps_left", 0) - sum("replaces" in why for _, why in buys))
        state["cash"] = round(state["cash"], 2)
        save_state(state)


def sell(bot: Trading212, state: dict, t212: str, pos: dict, why: str, execute: bool):
    info = state["positions"][t212]
    qty = min(info["qty"], pos["quantityAvailableForTrading"])
    proceeds = pos["walletImpact"]["currentValue"] * qty / pos["quantity"]
    if execute:
        try:
            _, qty = bot.market_order_rounded(t212, -qty)
        except RuntimeError as e:
            print(f"  sell failed for {t212}: {e}")
            return
        state["cash"] += proceeds
        del state["positions"][t212]
        save_state(state)
    log("SELL", t212, qty, f"{why}, ~{proceeds:.2f}", execute)


def buy_all(bot: Trading212, state: dict, buys: list, tmap: dict, positions: dict, execute: bool):
    time.sleep(5)  # account summary allows 1 call / 5 s
    summary = bot.summary()
    ccy = summary["currency"]
    held_value = sum(positions[t]["walletImpact"]["currentValue"] for t in state["positions"] if t in positions)
    unfilled = sum(i.get("cost", 0.0) for t, i in state["positions"].items() if t not in positions)
    equity = state["cash"] + held_value + unfilled
    slot = equity / N_POS
    rate = usd_per(ccy)
    cash = state["cash"]
    print(f"\nBot equity {equity:.2f} {ccy}, {slot:.2f} per stock, cash {cash:.2f}")
    for sym, why in buys:
        spend = min(slot, cash, summary["cash"]["availableToTrade"]) * (1 - config.CASH_BUFFER_PCT)
        if spend < 1 or (cash < slot * 0.5):
            print(f"  skip {sym}: not enough cash")
            continue
        px = last_price(lc.yahoo(sym))
        if not px or not rate:
            print(f"  skip {sym}: no price")
            continue
        t212 = tmap[sym]["ticker"]
        qty = math.floor(spend * rate / px * 1e4) / 1e4
        if qty <= 0:
            continue
        if execute:
            try:
                _, qty = bot.market_order_rounded(t212, qty)
            except RuntimeError as e:
                print(f"  order failed for {t212}: {e}")
                continue
            state["positions"][t212] = {"symbol": sym, "qty": qty, "entered": datetime.now(NY).date().isoformat(),
                                        "cost": round(spend, 2), "price_usd": round(px, 4)}
            state["cash"] -= spend
            save_state(state)
        cash -= spend
        log("BUY", t212, qty, f"{why}, ~{spend:.2f} {ccy} @ ${px:.2f}", execute)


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
