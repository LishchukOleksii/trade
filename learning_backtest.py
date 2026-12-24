"""Backtest and pre-train the learning bot on past insider filings.

    python learning_backtest.py --days 730

Replays history day by day with exactly the live bot's rules (learning_core.py):
decide at each close, trade at the next open, pay SIDE_COST on every buy and
every sell (FX fee + slippage), stop-loss on the day's low, and learn from each
day's candidates HORIZON trading days later, when their outcome is known. No
decision ever uses a price or an outcome from after the day it is made.

Three versions on the same days:
    learning      Thompson sampling + daily learning (what the live bot does)
    best guess    learns too, but always uses its best-guess weights (no exploring)
    no learning   the starting beliefs only, never updated
compared with buying and holding the S&P 500 (SPY) and small caps (IWM).

Writes data/learning_model.json, the "learning" version's state at the end.
The live bot starts from it, so it begins with the backtest's experience
instead of guesses. Also data/learning_backtest.csv (daily values) and
data/learning_backtest.png.

Caveats: OpenInsider history is complete (no survivorship bias in the
signals), but Yahoo has no prices for many companies that were later delisted,
and those trades are silently skipped. Several versions are compared, so the
best-looking one is flattered by chance. Read the per-half results.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import backtest as bt
import config
import learning_core as lc
from signals import score_trades

N_POS = getattr(config, "LEARNING_POSITIONS", 5)
STOP = getattr(config, "LEARNING_STOP_PCT", 0.10)
EXPLORE = getattr(config, "LEARNING_EXPLORE", 0.5)
MAX_SWAPS = getattr(config, "LEARNING_MAX_SWAPS_PER_DAY", 3)
MODEL_FILE = config.DATA_DIR / "learning_model.json"
VARIANTS = {"learning": EXPLORE, "best guess": 0.0, "no learning": 0.0}


def wide(prices: dict[str, pd.DataFrame], names: dict[str, str], days: pd.DatetimeIndex):
    """Open/Low/Close/Volume as days x tickers frames, columns in OpenInsider spelling."""
    out = {}
    for field in ("Open", "Low", "Close", "Volume"):
        out[field] = pd.DataFrame({names[y]: d[field] for y, d in prices.items() if y in names}).reindex(days)
    return out["Open"], out["Low"], out["Close"], out["Volume"]


def build(days_back: int, refresh: bool):
    hist = bt.load_history(days_back, refresh)
    sig = score_trades(hist)
    if sig.empty:
        raise SystemExit("No insider signals in the history.")
    names = {lc.yahoo(t): t for t in sig["ticker"].unique()}
    start = sig["filed_day"].min() - pd.Timedelta(days=150)
    end = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    prices = bt.load_prices(sorted(names) + ["SPY", "IWM"], start, end)
    if "SPY" not in prices:
        raise SystemExit("No SPY prices from Yahoo; try again later.")
    days = prices["SPY"].index[prices["SPY"].index >= start]
    O, L, C, V = wide(prices, names, days)
    spy = prices["SPY"].reindex(days)
    iwm = prices["IWM"].reindex(days) if "IWM" in prices else None

    panel = lc.price_panel(C, V)
    Cf = C.ffill(limit=3)
    fwd = Cf.shift(-lc.HORIZON) / O.shift(-1) - 1
    spy_fwd = spy["Close"].shift(-lc.HORIZON) / spy["Open"].shift(-1) - 1
    excess = fwd.sub(spy_fwd, axis=0)

    sim = days[days >= sig["filed_day"].min() + pd.Timedelta(days=lc.UNIVERSE_DAYS)]
    print(f"{len(sig)} scored filings, {len(names)} stocks, {len(prices) - 2} with prices; "
          f"simulating {sim[0]:%Y-%m-%d} -> {sim[-1]:%Y-%m-%d} ({len(sim)} days)")
    t0 = time.time()
    after = list(sim[1:]) + [sim[-1] + pd.offsets.BDay(1)]   # the session the decision trades on
    ins_by_day = {d: lc.insider_rows(sig, d, now=nxt) for d, nxt in zip(sim, after)}
    print(f"insider features per day built in {time.time() - t0:.0f}s")

    def universe(day, held):
        ins = ins_by_day[day]
        return lc.universe(ins, lc.price_rows(panel, day, set(ins.index) | set(held)), held=held)
    return dict(sim=sim, O=O, L=L, C=Cf, excess=excess, universe=universe, spy=spy, iwm=iwm)


# How the learning bot trades; trend_backtest.py passes its own settings.
CFG = {"features": None, "prior": None, "n_pos": N_POS, "stop": STOP, "max_swaps": MAX_SWAPS,
       "horizon": lc.HORIZON, "penalty": config.LEARNING_PENALTY_PER_DAY,
       "free": config.LEARNING_FREE_DAYS, "drift": None, "edge": None, "hold_periods": 1.0,
       "penalty_to_cash": False, "half_life": None, "cap": lc.DAY_WEIGHT_CAP,
       "draw_days": 1}


def simulate(ctx: dict, explore: float, learn: bool, seed: int = 0, cfg: dict | None = None):
    """Day-by-day replay. ctx: sim (days), O/L/C (wide open/low/close), excess (label per day
    and stock, known `horizon` sessions later), universe(day, held) -> raw features."""
    cfg = {**CFG, **(cfg or {})}
    feats, H, N_POS, STOP = cfg["features"], cfg["horizon"], cfg["n_pos"], cfg["stop"]
    sim, O, L, C = ctx["sim"], ctx["O"], ctx["L"], ctx["C"]
    cost = lc.SIDE_COST
    learner = lc.Learner(features=feats, prior=cfg["prior"], half_life=cfg["half_life"])
    cash, pos = 1.0, {}          # ticker -> {"units", "entry_px", "k", "amt"}
    pending = ([], [])
    memory, curve, trades, ics, exposure = {}, [], [], [], []

    def close_position(t, px, day, why):
        nonlocal cash
        p = pos.pop(t)
        proceeds = p["units"] * px * (1 - cost)
        cash += proceeds
        trades.append({"ticker": t, "entry": sim[p["k"]], "exit": day, "ret": proceeds / p["amt"] - 1,
                       "reason": why})

    def opening(t, day):
        """Today's open, or the last known price if the stock didn't trade (halted, delisted)."""
        o = O.at[day, t]
        return o if pd.notna(o) and o > 0 else pos[t]["last"]

    for k, day in enumerate(sim):
        # 1. Yesterday's decisions fill at today's open.
        sells, buys = pending
        for t in sells:
            if t in pos:
                close_position(t, opening(t, day), day, "model")
        equity = cash + sum(p["units"] * opening(t, day) for t, p in pos.items())
        slot = equity / N_POS
        for t in buys:
            px = O.at[day, t]
            if t in pos or len(pos) >= N_POS or pd.isna(px) or px <= 0 or cash < slot * 0.5:
                continue
            amt = min(slot, cash)
            cash -= amt
            pos[t] = {"units": amt * (1 - cost) / px, "entry_px": px, "k": k, "amt": amt, "last": px,
                      "stale": 0}

        # 2. Stop-loss during the day; give up on stocks with no prices for a week (delisted).
        for t, p in list(pos.items()):
            o, lo = O.at[day, t], L.at[day, t]
            stop = p["entry_px"] * (1 - STOP)
            if p["k"] < k and pd.notna(o) and o <= stop:
                close_position(t, o, day, "stop")          # gapped through the stop
            elif pd.notna(lo) and lc.stop_hit(p["entry_px"], lo, STOP):
                close_position(t, stop, day, "stop")
            elif pd.isna(C.at[day, t]):
                p["stale"] += 1
                if p["stale"] >= 5:
                    close_position(t, p["last"], day, "no prices")
            else:
                p["stale"] = 0
                p["last"] = C.at[day, t]

        # 3. Value at the close.
        curve.append((day, cash + sum(p["units"] * p["last"] for p in pos.values())))
        exposure.append(len(pos) / N_POS)

        # 4. Learn from the stocks seen HORIZON days ago: their outcome is known now.
        if learn:
            learner.fade()
            seen = memory.pop(k - H, None)
            if seen is not None:
                tickers, X = seen
                learner.learn(X, ctx["excess"].loc[sim[k - H]].reindex(tickers).to_numpy(), cap=cfg["cap"])

        # 5. Decide at the close; orders go in for tomorrow's open.
        if k == len(sim) - 1:
            break
        U = ctx["universe"](day, list(pos))
        if U.empty:
            pending = ([], [])
            continue
        R = lc.rank_features(U, feats)
        X = lc.design(R, feats)
        memory[k] = (list(R.index), X)
        w = learner.sample(np.random.default_rng([seed, k // cfg["draw_days"]]), explore)
        pred = dict(zip(R.index, X @ w))
        y = ctx["excess"].loc[day].reindex(R.index)
        best = pd.Series(X @ learner.mean(), index=R.index)
        if y.notna().sum() >= 10:
            ics.append((day, best[y.notna()].rank().corr(y.dropna().rank())))
        held_days = {t: k - p["k"] for t, p in pos.items()}
        s, b = lc.decide(pred, held_days, N_POS, cost, swaps_left=cfg["max_swaps"], penalty=cfg["penalty"],
                         free=cfg["free"], market_drift=cfg["drift"], edge=cfg["edge"],
                         hold_periods=cfg["hold_periods"], penalty_to_cash=cfg["penalty_to_cash"])
        pending = ([t for t, _ in s], [t for t, _ in b])

    return {"equity": pd.Series(dict(curve)), "trades": pd.DataFrame(trades), "ic": pd.Series(dict(ics)),
            "learner": learner, "invested": float(np.mean(exposure))}


def stats(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    return {"end": eq.iloc[-1] / eq.iloc[0], "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
            "vol": r.std() * np.sqrt(252), "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() else np.nan,
            "dd": (eq / eq.cummax() - 1).min()}


def run_variants(ctx: dict, cfg: dict | None = None) -> dict:
    out = {"curves": {}, "logs": {}, "ics": {}, "invested": {}, "final": None}
    for name, explore in VARIANTS.items():
        t0 = time.time()
        res = simulate(ctx, explore if name == "learning" else 0.0, learn=name != "no learning", cfg=cfg)
        out["curves"][name], out["logs"][name] = res["equity"], res["trades"]
        out["ics"][name], out["invested"][name] = res["ic"], res["invested"]
        if name == "learning":
            out["final"] = res["learner"]
        print(f"  {name}: {time.time() - t0:.0f}s")
    return out


def report(res: dict, ctx: dict, *, title: str, model_file, features=None, prior=None, save=True,
           cfg: dict | None = None, extra: dict | None = None, csv_name="learning_backtest.csv",
           png_name="learning_backtest.png"):
    """Print the comparison table and what was learned; save the model, daily values and chart."""
    cfg = {**CFG, **(cfg or {})}
    features = features or lc.FEATURES
    prior = lc.PRIOR if prior is None else prior
    curves, logs, ics, invested, final = res["curves"], res["logs"], res["ics"], res["invested"], res["final"]
    sim = ctx["sim"]
    for label, b in (("S&P 500 (SPY)", ctx.get("spy")), ("Small caps (IWM)", ctx.get("iwm"))):
        if b is not None:
            curves[label] = b["Close"].reindex(sim).ffill()
    yrs = (sim[-1] - sim[0]).days / 365.25
    half = sim[len(sim) // 2]

    print(f"\n{title}: {sim[0]:%Y-%m-%d} -> {sim[-1]:%Y-%m-%d}, {cfg['n_pos']} positions, "
          f"{lc.SIDE_COST:.2%} cost per buy and per sell, stop {cfg['stop']:.0%}, horizon {cfg['horizon']} days"
          + (f", holding penalty {cfg['penalty']:.2%}/day after {cfg['free']:g} days" if cfg["penalty"] else ""))
    print(f"{'':18}{'€100 ->':>8}{'per yr':>8}{'vol':>7}{'Sharpe':>7}{'max DD':>8}"
          f"{'1st half':>9}{'2nd half':>9}{'invested':>9}{'trades/yr':>10}{'avg hold':>9}{'win':>5}"
          f"{'IC':>7}{'IC t':>6}")
    for name, eq in curves.items():
        m = stats(eq)
        h1 = eq.loc[:half].iloc[-1] / eq.iloc[0] - 1
        h2 = eq.iloc[-1] / eq.loc[:half].iloc[-1] - 1
        line = (f"{name:18}{100 * m['end']:8.0f}{m['cagr']:+8.1%}{m['vol']:7.1%}{m['sharpe']:7.2f}"
                f"{m['dd']:8.1%}{h1:+9.1%}{h2:+9.1%}")
        t = logs.get(name)
        if t is not None and len(t):
            hold = (t["exit"] - t["entry"]).dt.days.mean()
            ic = ics[name].dropna()
            ic_t = ic.mean() / ic.std() * np.sqrt(len(ic)) if len(ic) > 2 and ic.std() else np.nan
            line += (f"{invested[name]:9.0%}{len(t) / yrs:10.0f}{hold:8.1f}d{(t['ret'] > 0).mean():5.0%}"
                     f"{ic.mean():+7.3f}{ic_t:6.1f}")
        print(line)
    print("\nIC = how well the best-guess predictions ranked the next period's winners (rank correlation,"
          "\nout of sample). 0.02-0.05 is useful for a stock signal; t around 2 or more is needed to trust it.")

    if final is not None:
        w = final.weights()
        print(f"\nWhat the learning version learned (expected extra return over {cfg['horizon']} days, "
              "top-ranked vs middle stock):")
        for n in features:
            print(f"  {n:12} {w[n] * 0.5:+.2%}   (started at {prior.get(n, 0) * 0.5:+.2%})")
        print(f"  {'average':12} {w['intercept']:+.2%}  per {cfg['horizon']} days vs the S&P 500")
        reasons = logs["learning"]["reason"].value_counts().to_dict() if len(logs["learning"]) else {}
        print(f"\nExits of the learning version: {reasons}")
        if save:
            model_file.write_text(json.dumps({"trained_until": f"{sim[-1]:%Y-%m-%d}", **(extra or {}),
                                              "model": final.to_dict()}, indent=1))
            print(f"\nSaved the learned model to data/{model_file.name}; the live bot starts from it.")

    pd.DataFrame(curves).to_csv(config.DATA_DIR / csv_name)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for n, eq in curves.items():
            ax.plot(eq.index, 100 * eq / eq.iloc[0], label=n, lw=2.2 if n == "learning" else 1.2,
                    color="black" if n.startswith("S&P") else None)
        ax.set_ylabel("€ (start = 100)")
        ax.legend(fontsize=8)
        ax.set_title(f"{title} vs indexes, after costs")
        plt.tight_layout()
        plt.savefig(config.DATA_DIR / png_name, dpi=120)
        print(f"Chart saved to data/{png_name}")
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=730, help="days of insider history (cached by backtest.py)")
    ap.add_argument("--refresh", action="store_true", help="re-download the insider history")
    ap.add_argument("--no-save", action="store_true", help="don't write data/learning_model.json")
    args = ap.parse_args()

    ctx = build(args.days, args.refresh)
    res = run_variants(ctx)
    report(res, ctx, title="Learning bot (insider + momentum, weekly horizon)", model_file=MODEL_FILE,
           save=not args.no_save, extra={"days_of_history": args.days})


if __name__ == "__main__":
    main()
