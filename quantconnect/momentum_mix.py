# region imports
from AlgorithmImports import *
# endregion
"""
Fixed 50/50 mix of plain momentum and residual + quality momentum, rechecked
on QuantConnect's survivorship-free data (same rules as momentum_regime.py).

Universe: the S&P 500 as it was on each date (SPY's holdings), including
companies later removed. Quality uses Morningstar fundamentals, which
QuantConnect provides as they were known at the time.

Each month, 30 minutes after the open on the first trading day, using closes
up to the previous day:
- Plain sleeve: top 10 by return from 12 months ago to 1 month ago.
- Residual + quality sleeve: top 10 by the average of two percentile ranks:
    residual momentum (Blitz, Huij & Martens 2011): over the same window, the
        return not explained by the market (S&P 500 beta from that window),
        divided by the volatility of that unexplained part;
    quality: gross profit / total assets (Novy-Marx 2013), ROA if missing.
- PLAIN_WEIGHT of the portfolio goes to the plain sleeve, the rest to the other,
  equal weight inside each; a stock in both sleeves gets both shares.
- 0.1% slippage per trade plus QuantConnect's default commissions.

How to run: new Python project, paste this file as main.py, Backtest. Then
set PLAIN_WEIGHT = 1.0 (plain only) and 0.0 (residual + quality only) and run
again, so all three can be compared on the same data.
"""

PLAIN_WEIGHT = 0.5
TOP_N = 10
START_YEAR = 2013
SLIPPAGE = 0.001
LONG, SKIP = 252, 21          # 12-month window, skipping the most recent month


class MomentumMixAlgorithm(QCAlgorithm):

    def initialize(self):
        self.plain_weight = float(self.get_parameter("plain_weight") or PLAIN_WEIGHT)
        self.set_start_date(int(self.get_parameter("start_year") or START_YEAR), 1, 1)
        self.set_cash(100_000)
        self.universe_settings.resolution = Resolution.DAILY
        self.set_security_initializer(
            lambda security: security.set_slippage_model(ConstantSlippageModel(SLIPPAGE)))

        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.members = []
        self.quality = {}
        self.add_universe(self.universe.etf(self.spy, self.universe_settings, self.select_members))
        self.add_universe(self.select_fundamentals)   # only records quality, adds no securities

        self.schedule.on(self.date_rules.month_start(self.spy),
                         self.time_rules.after_market_open(self.spy, 30),
                         self.rebalance)

    def select_members(self, constituents):
        self.members = [c.symbol for c in constituents]
        return self.members

    def select_fundamentals(self, fundamental):
        members = set(self.members)
        for f in fundamental:
            if f.symbol not in members or not f.has_fundamental_data:
                continue
            assets = f.financial_statements.balance_sheet.total_assets.twelve_months
            gross = f.financial_statements.income_statement.gross_profit.twelve_months
            if assets and assets > 0 and gross:
                self.quality[f.symbol] = gross / assets
            elif f.operation_ratios.roa.value:
                self.quality[f.symbol] = f.operation_ratios.roa.value
        return []

    def scores(self):
        """Plain momentum, residual momentum and quality, as pandas Series indexed by Symbol."""
        symbols = list(self.members)
        history = self.history(symbols + [self.spy], LONG + 1, Resolution.DAILY)
        if history.empty or "close" not in history:
            return None
        closes = history["close"].unstack(level=0)
        if len(closes) < LONG + 1:
            return None
        lookup = {}
        for s in symbols + [self.spy]:
            for key in (s, str(s), str(s.id), s.value):
                lookup[key] = s
        closes.columns = [lookup.get(c) or lookup.get(str(c)) for c in closes.columns]
        closes = closes.loc[:, [c is not None for c in closes.columns]]
        if self.spy not in closes.columns:
            return None

        plain = closes.iloc[-SKIP - 1] / closes.iloc[0] - 1
        rets = closes.pct_change().iloc[1:-SKIP]            # the 12-1 month window, daily
        m = rets[self.spy]
        stocks = rets.drop(columns=[self.spy])
        beta = stocks.apply(lambda r: r.cov(m)) / m.var()
        resid_sum = stocks.sum() - beta * m.sum()
        resid_var = stocks.var() - beta ** 2 * m.var()
        residual = resid_sum / (resid_var.clip(lower=1e-10) * len(rets)) ** 0.5

        plain = plain.drop(self.spy, errors="ignore").dropna()
        quality = pd.Series({s: q for s, q in self.quality.items() if s in residual.index}, dtype=float)
        return plain, residual.dropna(), quality

    def rebalance(self):
        s = self.scores()
        if s is None:
            return
        plain, residual, quality = s
        plain_top = list(plain.sort_values(ascending=False).index[:TOP_N])
        combo = (residual.rank(pct=True) + quality.rank(pct=True)) / 2
        rq_top = list(combo.dropna().sort_values(ascending=False).index[:TOP_N])
        if not rq_top:                                   # no quality data yet: residual alone
            rq_top = list(residual.sort_values(ascending=False).index[:TOP_N])

        weights = {}
        for t in plain_top:
            weights[t] = weights.get(t, 0) + self.plain_weight / len(plain_top)
        for t in rq_top:
            weights[t] = weights.get(t, 0) + (1 - self.plain_weight) / len(rq_top)
        weights = {t: w for t, w in weights.items() if w > 0}
        self.log(f"plain: {', '.join(t.value for t in plain_top)} | "
                 f"resid+quality: {', '.join(t.value for t in rq_top)}")
        self.set_holdings([PortfolioTarget(t, w) for t, w in weights.items()], True)
