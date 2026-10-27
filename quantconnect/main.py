# region imports
from AlgorithmImports import *
# endregion
"""
Momentum + trend filter, rechecked on QuantConnect's survivorship-free data.

Same rules as momentum.py / quant.py in this repo, but the stock universe is
the S&P 500 exactly as it was on each date (from SPY's historical holdings),
INCLUDING companies that were later removed, went bankrupt or were acquired.
That removes the main remaining bias in the local backtest.

How to run: paste this file into a new Python project on quantconnect.com as
main.py, press Backtest. Run it three times, changing MOMENTUM_WEIGHT (or the
"momentum_weight" project parameter):
    1.0 -> pure momentum (top 10 S&P 500 stocks)
    0.5 -> 50% momentum + 50% Nasdaq trend filter
    0.3 -> 30% momentum + 70% Nasdaq trend filter
and compare each result with the SPY benchmark line QuantConnect draws.

Rules
- Monthly, 30 minutes after the open on the first trading day, using closes
  up to the previous day.
- Momentum sleeve: S&P 500 members ranked by return from 12 months ago to 1
  month ago; hold the top TOP_N, equal weight.
- Trend sleeve (Faber 2007): QQQ if its last close is above its 200-day
  average, otherwise SHY (short-term Treasuries, i.e. cash).
- 0.1% slippage per trade plus QuantConnect's default commission model.

Difference from the local momentum.py: here every position is reset to equal
weight each month (the textbook version); locally, winners were left to grow.
"""

MOMENTUM_WEIGHT = 1.0   # share of the portfolio in the momentum sleeve; the rest goes to the trend sleeve
TOP_N = 10
START_YEAR = 2013       # same start as the local test; try 2008 to include the financial crisis
SLIPPAGE = 0.001


class MomentumTrendAlgorithm(QCAlgorithm):

    def initialize(self):
        self.momentum_weight = float(self.get_parameter("momentum_weight") or MOMENTUM_WEIGHT)
        self.top_n = int(self.get_parameter("top_n") or TOP_N)
        start_year = int(self.get_parameter("start_year") or START_YEAR)

        self.set_start_date(start_year, 1, 1)
        self.set_cash(100_000)  # large enough that whole-share rounding doesn't distort results
        self.universe_settings.resolution = Resolution.DAILY
        self.set_security_initializer(
            lambda security: security.set_slippage_model(ConstantSlippageModel(SLIPPAGE)))

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.qqq = self.add_equity("QQQ", Resolution.DAILY).symbol
        self.shy = self.add_equity("SHY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)

        # Point-in-time S&P 500 members, from SPY's holdings on each date.
        self.members = []
        if self.momentum_weight > 0:
            self.add_universe(self.universe.etf(self.spy, self.universe_settings, self.select_members))

        self.schedule.on(self.date_rules.month_start(self.spy),
                         self.time_rules.after_market_open(self.spy, 30),
                         self.rebalance)

    def select_members(self, constituents):
        self.members = [c.symbol for c in constituents]
        return self.members

    def top_momentum(self):
        if not self.members:
            return []
        history = self.history(self.members, 253, Resolution.DAILY)
        if history.empty or "close" not in history:
            return []
        closes = history["close"].unstack(level=0)
        if len(closes) < 253:
            return []
        momentum = (closes.iloc[-22] / closes.iloc[-253] - 1).dropna().sort_values(ascending=False)

        # History columns may come back as Symbols or as strings; map both to Symbols.
        lookup = {}
        for s in self.members:
            for key in (s, str(s), str(s.id), s.value):
                lookup[key] = s
        top = []
        for col in momentum.index:
            sym = lookup.get(col) or lookup.get(str(col))
            if sym is not None:
                top.append(sym)
            if len(top) == self.top_n:
                break
        return top

    def trend_asset(self):
        closes = self.history(self.qqq, 200, Resolution.DAILY)["close"]
        return self.qqq if closes.iloc[-1] > closes.mean() else self.shy

    def rebalance(self):
        targets = {}
        if self.momentum_weight > 0:
            top = self.top_momentum()
            for s in top:
                targets[s] = targets.get(s, 0) + self.momentum_weight / len(top)
            if top:
                self.log(f"momentum top {len(top)}: {', '.join(s.value for s in top)}")
        trend_weight = 1 - self.momentum_weight
        if trend_weight > 0:
            asset = self.trend_asset()
            targets[asset] = targets.get(asset, 0) + trend_weight
            self.log(f"trend sleeve: {asset.value}")
        if targets:
            # True = sell anything not in the targets (stocks that left the top N or the index)
            self.set_holdings([PortfolioTarget(s, w) for s, w in targets.items()], True)
