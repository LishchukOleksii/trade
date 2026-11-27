"""Shared brain of the learning bot: features, the learner and the swap rule.

Used by learning_bot.py (live) and learning_backtest.py (history), so the bot
trades on exactly the inputs and rules it was tested and trained on.

The idea in one paragraph
-------------------------
Every day the bot looks at the stocks that company insiders bought in the last
UNIVERSE_DAYS (public SEC Form 4 filings) plus whatever it holds. For each one
it predicts the return over the next HORIZON trading days minus the S&P 500,
from insider features (how big, how senior, how many insiders, how fresh) and
momentum features (recent returns, distance to the 20-day high, volume surge).
It holds the best few. It sells a holding as soon as another stock is expected
to do better by more than the cost of switching, and it learns: HORIZON days
later it sees what really happened to every stock it looked at, and updates
its weights. That is a contextual bandit, the simplest kind of reinforcement
learning: act, observe the reward, adjust.
"""
import math

import numpy as np
import pandas as pd

import config

# --- Settings (also in config.py; defaults here so the module works alone) --
HORIZON = getattr(config, "LEARNING_HORIZON_DAYS", 5)          # trading days a prediction covers
UNIVERSE_DAYS = getattr(config, "LEARNING_UNIVERSE_DAYS", 30)  # insider filings this recent are candidates
MIN_PRICE = getattr(config, "LEARNING_MIN_PRICE", 5.0)         # today's price, not the insider's price
MIN_DOLLAR_VOLUME = getattr(config, "LEARNING_MIN_DOLLAR_VOLUME", 2_000_000)
SIDE_COST = config.FX_FEE_PCT + config.SLIPPAGE_PCT            # cost of one buy or one sell
# Predictions are returns MINUS the S&P 500. Cash earns ~0, so to compare a stock
# with cash, add what the market itself returns over HORIZON days (~8%/yr long run).
MARKET_DRIFT = getattr(config, "LEARNING_MARKET_DRIFT", 0.0015)
LABEL_CLIP = 0.30           # one +300% biotech week must not dominate the learning
DAY_WEIGHT_CAP = 20.0       # stocks move together on a day: a day counts as at most ~20 lessons

INSIDER_FEATURES = [
    "ins_score",    # best score from signals.py among this stock's filings in the window
    "ins_cluster",  # distinct insiders who bought in the window
    "ins_value",    # $ bought in the window (log)
    "ins_fresh",    # minus the days since the latest filing (newer = higher)
    "ins_role",     # most senior buyer (CEO 2 ... 10% owner 0.3)
    "ins_recent",   # fading signal strength: sum of scores x 0.5^(days since filing / 5)
]
PRICE_FEATURES = [
    "ret_1d",       # yesterday's return
    "ret_5d",       # last week
    "ret_20d",      # last month
    "ret_60d",      # last 3 months
    "near_high",    # close / highest close of the last 20 days
    "trend_50",     # close / 50-day average - 1
    "rel_volume",   # 5-day / 60-day average volume (is the stock "in play"?)
    "volatility",   # 20-day standard deviation of daily returns
    "liquidity",    # log of 20-day average dollar volume (size)
]
FEATURES = INSIDER_FEATURES + PRICE_FEATURES

# Starting beliefs, used until the bot has learned something (or been pre-trained
# with learning_backtest.py). Units: extra return over HORIZON days for the
# highest-ranked stock vs the middle one, per feature. They are educated guesses
# from the literature (insider clusters, 3-12 month momentum, 52-week-high
# proximity, 1-week reversal), deliberately small: the data overrules them fast.
PRIOR = {
    "ins_score": 0.004, "ins_cluster": 0.002, "ins_value": 0.002, "ins_fresh": 0.003, "ins_role": 0.001,
    "ins_recent": 0.003,
    "ret_1d": -0.002, "ret_5d": -0.001, "ret_20d": 0.002, "ret_60d": 0.004,
    "near_high": 0.003, "trend_50": 0.002, "rel_volume": 0.002, "volatility": 0.0, "liquidity": 0.0,
}
INSIDER_FILL = {"ins_score": 0.0, "ins_cluster": 0.0, "ins_value": 0.0, "ins_fresh": -999.0, "ins_role": 0.0,
                "ins_recent": 0.0}


# =============================================================================
# Features
# =============================================================================
def yahoo(symbol: str) -> str:
    """'BRK.B' -> 'BRK-B' (Yahoo's spelling)."""
    return symbol.replace(".", "-")


def price_panel(C: pd.DataFrame, V: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Price features for every stock and day (wide frames: days x tickers),
    each known at that day's close. Also returns 'close' and 'dollar_volume' for filters."""
    C = C.ffill(limit=3)              # a thinly traded day without a print is not a crash
    V = V.fillna(0.0)
    r = C.pct_change(fill_method=None)
    dollar = (C * V).rolling(20).mean()
    return {
        "ret_1d": r,
        "ret_5d": C / C.shift(5) - 1,
        "ret_20d": C / C.shift(20) - 1,
        "ret_60d": C / C.shift(60) - 1,
        "near_high": C / C.rolling(20).max(),
        "trend_50": C / C.rolling(50).mean() - 1,
        "rel_volume": V.rolling(5).mean() / V.rolling(60).mean().replace(0, np.nan),
        "volatility": r.rolling(20).std(),
        "liquidity": np.log10(dollar.where(dollar > 0)),
        "close": C,
        "dollar_volume": dollar,
    }


def price_rows(panel: dict[str, pd.DataFrame], day, tickers) -> pd.DataFrame:
    """One row per ticker with the price features at `day`'s close."""
    cols = {}
    for name in PRICE_FEATURES + ["close", "dollar_volume"]:
        frame = panel[name]
        row = frame.loc[day] if day in frame.index else pd.Series(dtype=float)
        cols[name] = row.reindex(list(tickers))
    return pd.DataFrame(cols)


def insider_rows(sig: pd.DataFrame, day, window: int = UNIVERSE_DAYS, now=None) -> pd.DataFrame:
    """Insider features per ticker from the scored signals (signals.score_trades output)
    with a filing day in (day - window, day]. One row per ticker.

    `now` is the day the bot trades on them; ages are counted to it. Live that is
    today; in the backtest it is the session after `day` (decide at the close,
    trade at the next open), so a filing from last night is 1 day old in both."""
    day = pd.Timestamp(day).normalize()
    now = day if now is None else pd.Timestamp(now).normalize()
    if sig.empty or "filed_day" not in sig:
        return pd.DataFrame(columns=INSIDER_FEATURES)
    lo = day - pd.Timedelta(days=window)
    s = sig[(sig["filed_day"] > lo) & (sig["filed_day"] <= day)]
    if s.empty:
        return pd.DataFrame(columns=INSIDER_FEATURES)
    age = (now - s["filed_day"]).dt.days
    s = s.assign(recent=s["score"] * 0.5 ** (age / 5.0))
    g = s.groupby("ticker")
    out = pd.DataFrame({
        "ins_score": g["score"].max(),
        "ins_cluster": g["who_all"].agg(lambda w: len(set("|".join(w).split("|")))),
        "ins_value": np.log10(1 + g["value_usd"].sum()),
        "ins_fresh": -(now - g["filed_day"].max()).dt.days.astype(float),
        "ins_role": g["role"].max(),
        "ins_recent": g["recent"].sum(),
    })
    return out


def universe(ins: pd.DataFrame, prices: pd.DataFrame, held=()) -> pd.DataFrame:
    """Join insider and price features, keep tradable candidates plus everything held.

    Filters use TODAY's price and trading volume, so a stock an insider bought at
    $12 that now trades at $1.89 is out (the insider bot's filter checks only the
    insider's price)."""
    tickers = sorted(set(ins.index) | set(held))
    X = prices.reindex(tickers).join(ins.reindex(tickers))
    for c, v in INSIDER_FILL.items():
        X[c] = X[c].fillna(v)
    ok = (X["close"] >= MIN_PRICE) & (X["dollar_volume"] >= MIN_DOLLAR_VOLUME)
    return X[ok | X.index.isin(list(held))]


def rank_features(X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Each feature as a rank among today's stocks, from -0.5 (lowest) to +0.5 (highest).
    Missing values get 0 (the middle). Ranks keep calm and wild markets on one scale."""
    F = X[features or FEATURES].astype(float)
    R = (F.rank() - 0.5) / F.count().replace(0, np.nan) - 0.5
    return R.fillna(0.0)


def zscore_features(X: pd.DataFrame, features: list[str], clip: float = 3.0) -> pd.DataFrame:
    """Each feature in standard deviations from today's average, capped at +-clip.
    Unlike ranks this keeps the SIZE of a move (a stock up 3% in the last hour scores
    far above one up 0.5%), which is what intraday momentum is about. Missing = 0."""
    F = X[features].astype(float)
    Z = (F - F.mean()) / F.std().replace(0, np.nan)
    return Z.clip(-clip, clip).fillna(0.0)


def design(R: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    """Model input: a column of ones (the average stock) plus the ranked features."""
    return np.column_stack([np.ones(len(R)), R[features or FEATURES].to_numpy(dtype=float)])


# =============================================================================
# The learner
# =============================================================================
class Learner:
    """Bayesian linear regression that keeps learning, with Thompson sampling.

    Predicts each stock's return over the next HORIZON days minus the S&P 500.
    - Learns from every stock it looked at, not only the ones it bought, so it
      gets ~100 lessons a day instead of a handful.
    - Old lessons fade (half-life HALF_LIFE trading days), so it adapts when
      what works in the market changes.
    - Decides with one random draw of weights from what it believes (Thompson
      sampling): while unsure, the draws differ and it tries different stocks
      (exploration); as evidence piles up, the draws agree (exploitation).
    """

    def __init__(self, prior: dict | None = None, prior_strength: float = 400.0,
                 half_life: float | None = None, noise: float = 0.06, features: list[str] | None = None,
                 feature_var: float = 1 / 12):
        # features/prior default to the learning bot's; the trend and momentum bots pass their own.
        self.names = ["intercept"] + list(features or FEATURES)
        d = len(self.names)
        prior = (PRIOR if features is None else {}) if prior is None else prior
        self.w0 = np.array([prior.get(n, 0.0) for n in self.names])
        # prior_strength = how many lessons the starting beliefs are worth. 400 = about
        # 20 trading days of live learning (a day counts as at most DAY_WEIGHT_CAP lessons);
        # it also keeps the first random draws small (about +-1% per feature weight).
        self.lam = float(prior_strength)
        self.A = np.zeros((d, d))
        self.b = np.zeros(d)
        self.n = 0.0          # (faded) number of lessons
        self.sse = 0.0        # (faded) squared prediction errors, for the noise level
        self.noise0 = noise
        self.feature_var = feature_var   # 1/12 for ranks in -0.5..0.5, 1 for z-scores
        hl = half_life or getattr(config, "LEARNING_HALF_LIFE_DAYS", 250)
        self.gamma = 0.5 ** (1 / hl)

    # --- learning -----------------------------------------------------------
    def fade(self, days: float = 1.0):
        f = self.gamma ** days
        self.A *= f
        self.b *= f
        self.n *= f
        self.sse *= f

    def learn(self, X: np.ndarray, y: np.ndarray, cap: float = DAY_WEIGHT_CAP, clip: float = LABEL_CLIP):
        """X from design(), y = realised return minus the S&P 500 over the horizon.
        cap: one snapshot counts as at most this many independent lessons."""
        y = np.clip(np.asarray(y, dtype=float), -clip, clip)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        if not len(y):
            return
        w = min(1.0, cap / len(y))
        resid = y - X @ self.mean()
        self.sse += w * float(resid @ resid)
        self.n += w * len(y)
        self.A += w * (X.T @ X)
        self.b += w * (X.T @ y)

    # --- beliefs ------------------------------------------------------------
    def noise_var(self) -> float:
        k = 50.0  # the assumed noise level counts as 50 lessons
        return (self.sse + k * self.noise0 ** 2) / (self.n + k)

    def _precision(self) -> np.ndarray:
        # Prior precision scaled so prior_strength is in "lessons" (features have variance ~1/12).
        P = np.eye(len(self.names)) * self.lam * self.feature_var
        P[0, 0] = self.lam  # intercept input is always 1
        return P

    def mean(self) -> np.ndarray:
        P0 = self._precision()
        return np.linalg.solve(P0 + self.A, P0 @ self.w0 + self.b)

    def cov(self) -> np.ndarray:
        return self.noise_var() * np.linalg.inv(self._precision() + self.A)

    def sample(self, rng: np.random.Generator, explore: float = 1.0) -> np.ndarray:
        """One plausible set of weights. explore=0 returns the best guess."""
        m = self.mean()
        if explore <= 0:
            return m
        L = np.linalg.cholesky(self.cov() + 1e-12 * np.eye(len(m)))
        return m + explore * (L @ rng.standard_normal(len(m)))

    def weights(self) -> pd.Series:
        return pd.Series(self.mean(), index=self.names)

    # --- storage ------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"names": self.names, "w0": self.w0.tolist(), "lam": self.lam, "A": self.A.tolist(),
                "b": self.b.tolist(), "n": self.n, "sse": self.sse, "noise0": self.noise0,
                "gamma": self.gamma, "feature_var": self.feature_var}

    @classmethod
    def from_dict(cls, d: dict, features: list[str] | None = None) -> "Learner":
        if d.get("names") != ["intercept"] + list(features or FEATURES):
            raise ValueError("saved model has different features; delete it to start fresh")
        m = cls(features=features)
        m.w0, m.lam = np.array(d["w0"]), d["lam"]
        m.A, m.b = np.array(d["A"]), np.array(d["b"])
        m.n, m.sse, m.noise0, m.gamma = d["n"], d["sse"], d["noise0"], d["gamma"]
        m.feature_var = d.get("feature_var", 1 / 12)
        return m


def day_rng(day) -> np.random.Generator:
    """Same random draw for the whole day, so 15-minute runs don't flip-flop."""
    return np.random.default_rng(int(pd.Timestamp(day).strftime("%Y%m%d")))


def week_rng(day) -> np.random.Generator:
    """Same random draw for the whole week (the trend bot is judged a week at a time)."""
    y, w, _ = pd.Timestamp(day).isocalendar()
    return np.random.default_rng(y * 100 + w)


# =============================================================================
# The swap rule
# =============================================================================
def decide(pred: dict[str, float], held: dict[str, float], n_pos: int, side_cost: float = SIDE_COST,
           edge: float | None = None, swaps_left: int | None = None, min_hold: float = 1,
           blocked=(), penalty: float = 0.0, free: float = 0.0,
           market_drift: float | None = None, hold_periods: float = 1.0,
           penalty_to_cash: bool = True) -> tuple[list, list]:
    """What to sell and buy now.

    pred      expected return over the horizon minus the S&P 500, per stock
    held      {stock: time held} (trading days for the daily bots, hours for the intraday one)
    edge      extra expected gain demanded on top of costs (guards against noise)
    swaps_left how many "sell A to buy B" switches are still allowed today
    min_hold  a stock bought today is not sold today (except by the stop-loss)
    blocked   stocks the bot must not buy (held by another bot)
    penalty, free  holding-time penalty: a holding is scored as
              expected return - penalty * (time held - free), counted only after `free`.
              So the longer it waits, the better it must look to be kept (0 = no penalty).
    market_drift  the market's usual return over the horizon, to compare a stock with cash
    hold_periods  how many horizons a new holding is expected to be kept. Buying from cash
              pays a round trip once, so that cost is spread over them: 1 for a short-term
              trader, ~4 for the trend bot. A swap is judged on one horizon's advantage
              (predictions are about the next period), so it must beat the full switching cost.
    penalty_to_cash  True: the waiting penalty alone can make the bot sell to cash (momentum);
              False: it only makes a stale holding easier to swap for a better stock (trend),
              so the bot doesn't sell and re-buy just because time passed

    Rules, in order:
      1. Sell a holding expected to LOSE money over the horizon by more than `edge`
         (its return vs the market + the market's usual drift < -edge).
      2. Fill empty slots with the best stocks expected to make more than a round
         trip's cost (buy + sell, spread over hold_periods) + edge.
      3. Swap: while the best stock not held beats the weakest holding by more
         than the cost of switching (sell + buy) + edge, sell the weakest, buy the best.
    """
    edge = getattr(config, "LEARNING_MIN_EDGE", 0.0025) if edge is None else edge
    swaps_left = getattr(config, "LEARNING_MAX_SWAPS_PER_DAY", 3) if swaps_left is None else swaps_left
    drift = MARKET_DRIFT if market_drift is None else market_drift
    sells, buys = [], []
    hold = dict(held)

    def score(t):
        """Expected return of a holding minus its waiting-time penalty."""
        p = pred.get(t)
        return None if p is None else p - penalty * max(0.0, held[t] - free)

    for t, days in held.items():
        p = score(t) if penalty_to_cash else pred.get(t)
        if p is not None and days >= min_hold and p + drift < -edge:
            why = f"expected {pred[t]:+.2%} vs market"
            if p != pred[t]:
                why += f", {pred[t] - p:.2%} waiting penalty"
            sells.append((t, why))
            del hold[t]

    bar = 2 * side_cost / hold_periods + edge      # buying from cash
    swap_bar = 2 * side_cost + edge                # switching one stock for another
    queue = sorted(((p, t) for t, p in pred.items()
                    if t not in held and t not in blocked and p is not None and math.isfinite(p)
                    and p + drift > bar),
                   reverse=True)
    while len(hold) + len(buys) < n_pos and queue:
        p, t = queue.pop(0)
        buys.append((t, f"expected {p:+.2%} vs market"))

    while swaps_left > 0 and queue:
        eligible = [(score(t), t) for t, days in hold.items() if days >= min_hold and pred.get(t) is not None]
        if not eligible:
            break
        p_old, old = min(eligible)
        p_new, new = queue[0]
        if p_new - p_old <= swap_bar:
            break
        queue.pop(0)
        del hold[old]
        sells.append((old, f"swap for {new}: {p_old:+.2%} vs {p_new:+.2%}"))
        buys.append((new, f"expected {p_new:+.2%}, replaces {old}"))
        swaps_left -= 1
    return sells, buys


def stop_hit(entry_px: float, low: float, stop_pct: float | None = None) -> bool:
    stop_pct = getattr(config, "LEARNING_STOP_PCT", 0.10) if stop_pct is None else stop_pct
    return low <= entry_px * (1 - stop_pct)
