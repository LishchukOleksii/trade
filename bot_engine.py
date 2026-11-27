"""Plumbing shared by the trend and momentum bots: books, orders, learning, market data.

Each bot keeps its own books (cash, positions with share counts) in a state
file, logs its orders, and never touches a stock another bot holds. Positions
the bot inherited from an older version of itself are listed under "legacy" and
sold on the first runs; the money is credited once the sale has gone through.
"""
import json
import math
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

import config
import learning_core as lc

NY = ZoneInfo("America/New_York")
_daily_cache: dict = {}


# =============================================================================
# Market data
# =============================================================================
def sp500_symbols() -> list[str]:
    """Today's S&P 500 members in OpenInsider/Trading 212 spelling ('BRK.B')."""
    return pd.read_csv(config.DATA_DIR / "sp500.csv")["Symbol"].astype(str).tolist()


def _download(symbols: list[str], **kw) -> dict[str, pd.DataFrame]:
    out, todo = {}, sorted(set(symbols))
    for attempt in range(3):
        for n in range(0, len(todo), 80):
            chunk = todo[n:n + 80]
            raw = yf.download(chunk, auto_adjust=True, group_by="ticker", progress=False, threads=True, **kw)
            for s in chunk:
                try:
                    d = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                except KeyError:
                    continue
                if len(d) > 5:
                    out[s] = d
        todo = [s for s in todo if s not in out]
        if not todo or attempt == 2 or len(out) > 0.8 * len(set(symbols)):
            break
        time.sleep(20)  # usually a Yahoo rate limit
    return out


def daily_bars(symbols: list[str], today, period: str = "2y") -> dict[str, pd.DataFrame]:
    """Daily OHLCV (Yahoo symbols) for completed sessions only: today's unfinished bar is
    dropped so live features match the backtests. Cached for the run, so the trend and
    momentum bots share one download of the S&P 500."""
    want = sorted(set(symbols))
    key = (str(today), period)
    cache = _daily_cache.setdefault(key, {})
    missing = [s for s in want if s not in cache]
    if missing:
        got = _download(missing, period=period)
        for s in missing:
            d = got.get(s)
            cache[s] = None if d is None else d[d.index.normalize() < pd.Timestamp(today)]
    return {s: cache[s] for s in want if cache.get(s) is not None}


def intraday_bars(symbols: list[str], interval: str = "5m", period: str = "5d") -> dict[str, pd.DataFrame]:
    """Intraday bars with a naive New York time index (bar start times)."""
    out = _download(symbols, interval=interval, period=period, prepost=False)
    for s, d in out.items():
        idx = d.index
        if idx.tz is not None:
            idx = idx.tz_convert(NY).tz_localize(None)
        out[s] = d.set_axis(idx)
    return out


def last_price(symbol: str) -> float | None:
    px = yf.download(symbol, period="5d", auto_adjust=True, progress=False)["Close"]
    px = (px.iloc[:, 0] if isinstance(px, pd.DataFrame) else px).dropna()
    return float(px.iloc[-1]) if len(px) else None


def usd_per(currency: str) -> float | None:
    return 1.0 if currency == "USD" else last_price(f"{currency}USD=X")


def wide(bars: dict[str, pd.DataFrame], names: dict[str, str], field: str, index) -> pd.DataFrame:
    """One field of many tickers as a days x tickers frame; names maps Yahoo -> our spelling."""
    return pd.DataFrame({names[y]: d[field] for y, d in bars.items() if y in names}).reindex(index)


# =============================================================================
# Books and orders
# =============================================================================
class Books:
    """A bot's own money and positions, kept in data/<state_file>."""

    def __init__(self, name: str, state_file: str, log_file: str, budget: float, n_pos: int):
        self.name, self.budget, self.n_pos = name, budget, n_pos
        self.state_file = config.DATA_DIR / state_file
        self.log_file = config.DATA_DIR / log_file

    # --- state ---------------------------------------------------------------
    def load(self, legacy=None) -> dict:
        """legacy(old_state) -> {t212: {...}} turns an older bot's state into positions to sell."""
        old = json.loads(self.state_file.read_text()) if self.state_file.exists() else None
        if old and old.get("version") == 2:
            return old
        state = {"version": 2, "positions": {}, "legacy": {}, "cash": self.budget, "day": None,
                 "learned_through": None, "model": None}
        if old:
            state["cash"] = old.get("cash", self.budget)
            state["legacy"] = legacy(old) if legacy else {}
            print(f"{self.name}: switching from the old strategy; selling "
                  f"{', '.join(state['legacy']) or 'nothing'} first")
        return state

    def save(self, state: dict):
        self.state_file.write_text(json.dumps(state, indent=1))

    def log(self, action: str, ticker: str, qty: float, note: str, executed: bool):
        row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "action": action,
                             "ticker": ticker, "qty": qty, "note": note, "executed": executed}])
        row.to_csv(self.log_file, mode="a", header=not self.log_file.exists(), index=False)
        print(f"  {'' if executed else '[dry] '}{action:4} {ticker:12} qty={qty:<10} {note}")

    # --- housekeeping ----------------------------------------------------------
    def sell_legacy(self, bot, state: dict, positions: dict, execute: bool):
        """Sell what the old strategy left; credit the money once the position is gone."""
        for t212, info in list(state["legacy"].items()):
            pos = positions.get(t212)
            if pos is None:
                if info.get("sent"):
                    state["cash"] += info["value"]
                    print(f"  old position {t212} sold, ~{info['value']:.2f} credited")
                else:
                    print(f"  old position {t212} is no longer in the account; dropping it")
                if execute:
                    del state["legacy"][t212]
                continue
            qty = min(info.get("qty") or pos["quantityAvailableForTrading"], pos["quantityAvailableForTrading"])
            if info.get("sent") or qty <= 0:
                print(f"  old position {t212}: sale pending")
                continue
            value = pos["walletImpact"]["currentValue"] * qty / pos["quantity"]
            if execute:
                try:
                    _, qty = bot.market_order_rounded(t212, -qty)
                except RuntimeError as e:
                    print(f"  sell failed for {t212}: {e}")
                    continue
                info.update(sent=True, value=round(value, 2))
            self.log("SELL", t212, -abs(qty), f"switching strategy, ~{value:.2f}", execute)

    def forget_unfilled(self, state: dict, positions: dict, now: datetime, execute: bool, grace_days: int = 2):
        for t212, info in list(state["positions"].items()):
            if t212 in positions:
                continue
            entered = info["entered"][:10]
            if np.busday_count(entered, now.date()) <= grace_days:
                print(f"  {t212} order placed {entered}, not filled yet")
            else:
                print(f"  {t212} no longer in the account (never filled or sold by hand); forgetting it")
                if execute:
                    state["cash"] += info.get("cost", 0.0)
                    del state["positions"][t212]

    def stops(self, bot, state: dict, positions: dict, stop_pct: float, execute: bool):
        for t212 in list(state["positions"]):
            pos = positions.get(t212)
            if pos is None:
                continue
            change = pos["currentPrice"] / pos["averagePricePaid"] - 1
            if change <= -stop_pct:
                self.sell(bot, state, t212, pos, f"stop-loss {change:+.1%}", execute)

    # --- orders ----------------------------------------------------------------
    def sell(self, bot, state: dict, t212: str, pos: dict, why: str, execute: bool):
        info = state["positions"][t212]
        qty = min(info["qty"], pos["quantityAvailableForTrading"])
        if qty <= 0:
            print(f"  {t212}: nothing available to sell yet")
            return
        proceeds = pos["walletImpact"]["currentValue"] * qty / pos["quantity"]
        if execute:
            try:
                _, qty = bot.market_order_rounded(t212, -qty)
            except RuntimeError as e:
                print(f"  sell failed for {t212}: {e}")
                return
            state["cash"] += proceeds
            del state["positions"][t212]
            self.save(state)
        self.log("SELL", t212, -abs(qty), f"{why}, ~{proceeds:.2f}", execute)

    def buy(self, bot, state: dict, buys: list, tmap: dict, positions: dict, execute: bool,
            now: datetime) -> int:
        """Equal slices of the bot's equity. Returns how many orders went in."""
        time.sleep(5)  # account summary allows 1 call / 5 s
        summary = bot.summary()
        ccy = summary["currency"]
        equity = self.equity(state, positions)
        slot = equity / self.n_pos
        rate = usd_per(ccy)
        cash, done = state["cash"], 0
        print(f"\n{self.name} equity {equity:.2f} {ccy}, {slot:.2f} per stock, cash {cash:.2f}")
        for sym, why in buys:
            spend = min(slot, cash, summary["cash"]["availableToTrade"]) * (1 - config.CASH_BUFFER_PCT)
            if spend < 1 or cash < slot * 0.5:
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
                state["positions"][t212] = {"symbol": sym, "qty": qty,
                                            "entered": now.isoformat(timespec="minutes"),
                                            "cost": round(spend, 2), "price_usd": round(px, 4)}
                state["cash"] -= spend
                self.save(state)
            cash -= spend
            done += 1
            self.log("BUY", t212, qty, f"{why}, ~{spend:.2f} {ccy} @ ${px:.2f}", execute)
        return done

    @staticmethod
    def equity(state: dict, positions: dict) -> float:
        """The bot's money: cash + its positions now (unfilled orders at cost) + old positions
        still being sold."""
        value = state.get("cash", 0.0)
        for t212, info in state.get("positions", {}).items():
            p = positions.get(t212)
            value += p["walletImpact"]["currentValue"] * min(1.0, info["qty"] / p["quantity"]) if p \
                else info.get("cost", 0.0)
        for t212, info in state.get("legacy", {}).items():
            p = positions.get(t212)
            value += p["walletImpact"]["currentValue"] if p else info.get("value", 0.0)
        old_etf = state.get("holding")  # the first trend bot's format, until its first new run
        if old_etf and old_etf in positions:
            value += positions[old_etf]["walletImpact"]["currentValue"]
        return value


def blocked_symbols(symbols, tmap: dict, mine: dict, positions: dict) -> set[str]:
    """Not tradable on Trading 212, or held by another bot (or by hand)."""
    others = set(positions) - set(mine)
    return {s for s in symbols if s not in tmap or tmap[s]["ticker"] in others}


# =============================================================================
# Learning from daily snapshots (trend bot; the learning bot has its own copy)
# =============================================================================
def learn_daily(obs: pd.DataFrame, model: lc.Learner, state: dict, bars: dict, names: dict,
                horizon: int, features: list[str], cap: float = lc.DAY_WEIGHT_CAP) -> pd.DataFrame:
    """Label snapshots at least `horizon` sessions old with (close after `horizon` sessions /
    next session's open - 1) minus the S&P 500's, learn from them, and drop them."""
    if obs.empty or "SPY" not in bars:
        return obs
    spy = bars["SPY"]
    sessions = spy.index.normalize()
    last = state.get("learned_through")
    done = []
    for asof in sorted(obs["asof"].unique()):
        i = sessions.searchsorted(pd.Timestamp(asof))
        if i >= len(sessions) or sessions[i] != pd.Timestamp(asof) or i + horizon >= len(sessions):
            continue
        spy_ret = spy["Close"].iloc[i + horizon] / spy["Open"].iloc[i + 1] - 1
        snap = obs[obs["asof"] == asof].drop_duplicates("ticker", keep="last").set_index("ticker")
        y = []
        for t in snap.index:
            b = bars.get(lc.yahoo(t))
            try:
                b = b.set_axis(b.index.normalize())
                y.append(float(b["Close"].loc[sessions[i + horizon]] / b["Open"].loc[sessions[i + 1]] - 1 - spy_ret))
            except (AttributeError, KeyError, ZeroDivisionError):
                y.append(np.nan)
        y = np.array(y)
        R = lc.rank_features(snap, features)
        gap = max(1, i - sessions.searchsorted(pd.Timestamp(last))) if last else 1
        model.fade(gap)
        model.learn(lc.design(R, features), y, cap=cap)
        last = asof
        done.append(asof)
        if np.isfinite(y).any():
            print(f"  learned from {len(snap)} stocks seen on {asof} (average {np.nanmean(y):+.2%} vs S&P 500)")
    state["learned_through"] = last
    return obs[~obs["asof"].isin(done)].reset_index(drop=True)


def load_model(state: dict, model_file, features: list[str], prior: dict, **kw) -> lc.Learner:
    try:
        if state.get("model"):
            return lc.Learner.from_dict(state["model"], features)
        if model_file.exists():
            saved = json.loads(model_file.read_text())
            print(f"Starting from the pre-trained model (history up to {saved.get('trained_until')})")
            return lc.Learner.from_dict(saved["model"], features)
    except ValueError as e:
        print(f"Saved model not usable ({e}); starting from the built-in beliefs")
    print("Starting from built-in starting beliefs (pre-train with the backtest script)")
    return lc.Learner(features=features, prior=prior, **kw)
