# region imports
from AlgorithmImports import *
# endregion
"""
Weekly short-term reversal on the S&P 500, rechecked on QuantConnect's
survivorship-free data (same rules as ml_short_costs.py in this repo).

Why this test matters: the local backtest only had stocks that are in the
S&P 500 today. A strategy that buys recent losers is the one that bias
flatters most, because stocks that kept falling and were removed from the
index are missing there. Here the universe is SPY's actual holdings on each
date, including later-removed, bankrupt and acquired companies.

Rules (fixed in the local study before it was run):
- Every Monday, shortly before the close, using closes up to Friday: rank S&P
  500 members by last month's return (21 trading days), biggest losers first.
- Hold TOP_N stocks, equal weight. A holding is sold only when it is no
  longer among the BUFFER biggest losers; free slots are refilled with the
  biggest losers not yet held.
- 0.1% slippage per trade plus QuantConnect's default commissions. No 0.15%
  currency fee (USD account), so compare with the "USD balance" column of the
  local study.

How to run: new Python project on quantconnect.com, paste this file as
main.py, press Backtest. Then change BUFFER to 50 and run again. Optionally
set START_YEAR = 2008 to include the financial crisis.
"""

TOP_N = 10
BUFFER = 100          # sell a holding once it is no longer among the 100 biggest losers
LOOKBACK = 21         # trading days (one month)
START_YEAR = 2015     # same start as the local study
SLIPPAGE = 0.001


class WeeklyReversalAlgorithm(QCAlgorithm):

    def initialize(self):
        self.top_n = int(self.get_parameter("top_n") or TOP_N)
        self.buffer = int(self.get_parameter("buffer") or BUFFER)
        start_year = int(self.get_parameter("start_year") or START_YEAR)

        self.set_start_date(start_year, 1, 1)
        self.set_cash(100_000)
        self.universe_settings.resolution = Resolution.DAILY
        self.set_security_initializer(
            lambda security: security.set_slippage_model(ConstantSlippageModel(SLIPPAGE)))

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members = []
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self.select_members))

        # Monday, 10 minutes before the close: the signal uses Friday's close,
        # the trade happens at about Monday's close (a one-day delay, as in the local test).
        self.schedule.on(self.date_rules.week_start(self.spy),
                         self.time_rules.before_market_close(self.spy, 10),
                         self.rebalance)

    def select_members(self, constituents):
        self.members = [c.symbol for c in constituents]
        return self.members

    def ranked_losers(self):
        """S&P 500 members sorted from biggest one-month loss to biggest gain."""
        if not self.members:
            return []
        history = self.history(self.members, LOOKBACK + 1, Resolution.DAILY)
        if history.empty or "close" not in history:
            return []
        closes = history["close"].unstack(level=0)
        if len(closes) < LOOKBACK + 1:
            return []
        ret = (closes.iloc[-1] / closes.iloc[0] - 1).dropna().sort_values()

        lookup = {}
        for s in self.members:
            for key in (s, str(s), str(s.id), s.value):
                lookup[key] = s
        ranked = []
        for col in ret.index:
            sym = lookup.get(col) or lookup.get(str(col))
            if sym is not None:
                ranked.append(sym)
        return ranked

    def rebalance(self):
        ranked = self.ranked_losers()
        if not ranked:
            return
        still_losers = set(ranked[: self.buffer])
        held = [kv.key for kv in self.portfolio if kv.value.invested and kv.key != self.spy]
        keep = [s for s in held if s in still_losers]
        new = [s for s in ranked if s not in keep][: self.top_n - len(keep)]
        targets = keep + new
        if new or len(keep) != len(held):
            self.log(f"keep {len(keep)}, sell {len(held) - len(keep)}, buy {', '.join(s.value for s in new)}")
        # True = sell everything not in targets (dropped out of the buffer, or out of the index)
        self.set_holdings([PortfolioTarget(s, 1.0 / self.top_n) for s in targets], True)
