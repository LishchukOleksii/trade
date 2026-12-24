"""All tunable settings live here. Secrets come from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")

# --- Secrets / environment -------------------------------------------------
T212_API_KEY = os.getenv("T212_API_KEY", "")
T212_API_SECRET = os.getenv("T212_API_SECRET", "")
T212_ENV = os.getenv("T212_ENV", "demo")  # "demo" (practice money) or "live"
QUIVER_API_KEY = os.getenv("QUIVER_API_KEY", "")  # optional, adds Congress trades

# --- Signal filters --------------------------------------------------------
MIN_TRADE_VALUE_USD = 25_000    # ignore small insider buys (noise)
MIN_PRICE_USD = 10.0            # backtest: sub-$10 stocks dragged returns down
MAX_SIGNAL_AGE_DAYS = 3         # only act on filings this fresh
CLUSTER_WINDOW_DAYS = 14        # insiders buying the same stock within this window
MIN_SCORE = 3.0                 # minimum score to open a position
EXCLUDE_NAME_WORDS = ("fund", "trust", "acquisition", "spac", "etf", "capital corp")

# --- Portfolio rules -------------------------------------------------------
BUDGET = 1000.0                 # max money (account currency) the bot may use; None = whole account
MAX_POSITIONS = 5               # €1,000 / 5 = ~€200 per position
HOLD_DAYS = 30                  # calendar days to hold a position
STOP_LOSS_PCT = 0.25            # crash stop only; a tight 12% stop hurt in the backtest
TAKE_PROFIT_PCT = None          # e.g. 0.30 to sell at +30%; hurt in the backtest
CASH_BUFFER_PCT = 0.03          # keep a little cash so FX fees don't reject orders

# --- Trend bot (trend_bot.py, trend_backtest.py) ----------------------------
# Long-term features of S&P 500 stocks, a model trained on years of history,
# judged on the next week's return; holdings pay a penalty for every day held
# beyond TREND_FREE_DAYS (the "overhold" term).
TREND_BUDGET = 1000.0           # money (account currency) the trend bot manages
TREND_POSITIONS = 10            # stocks held at most (equal slices)
TREND_HORIZON_DAYS = 5          # each prediction covers the next week
TREND_FREE_DAYS = 5             # holding this many trading days costs nothing...
TREND_PENALTY_PER_DAY = 0.0005  # ...after that, each extra day held lowers its score by 0.05%
                                #    (a month over: -1%), so a stale holding must keep earning its place
TREND_EXPECTED_HOLD_WEEKS = 4   # buy/sell costs are spread over this many weekly predictions
TREND_MIN_EDGE = 0.001          # margin on top of costs
TREND_STOP_PCT = 0.15           # sell at -15% from the buy price, checked every run
TREND_MAX_SWAPS_PER_DAY = 1     # caps costs while the model is unsure (it decides once a day)
TREND_MIN_DOLLAR_VOLUME = 20_000_000
TREND_EXPLORE = 0.0             # random draw around the weights; 0.5 cost ~10 points a year in the backtest
TREND_USE_LEARNED = False       # learned weights did worse than the starting ones; it still learns in the background
TREND_HALF_LIFE_DAYS = 1250     # long memory for long-term patterns: lessons count half after ~5 years
TREND_LESSONS_PER_DAY = 40      # ~500 overlapping weekly outcomes a day count as ~40 independent lessons

# --- Momentum bot (momentum_bot.py, momentum_backtest.py) ---------------------
# Intraday: every 15 minutes, predicts the next hour for very liquid, lively
# S&P 500 stocks; holdings pay a waiting penalty for every hour held; flat
# before the close.
MOMENTUM_BUDGET = 1000.0        # money (account currency) the momentum bot manages
MOMENTUM_POSITIONS = 5          # stocks held at most
MOMENTUM_HORIZON_MIN = 60       # each prediction covers the next 60 minutes
MOMENTUM_PENALTY_PER_HOUR = 0.001  # waiting penalty: each hour held lowers a holding's score by 0.1%
MOMENTUM_STOP_PCT = 0.03        # intraday stop-loss, checked every run
MOMENTUM_UNIVERSE = 150         # the most volatile stocks among the very liquid ones, chosen daily
MOMENTUM_MIN_DOLLAR_VOLUME = 100_000_000  # 20-day average $ traded per day
MOMENTUM_MAX_SWAPS_PER_DAY = 10
MOMENTUM_MIN_EDGE = 0.001       # margin on top of costs (smaller than the daily bots': short horizon)
MOMENTUM_FIRST_BUY_MINUTES = 30  # no buying in the first 30 minutes (opening noise, no history yet)
MOMENTUM_LAST_BUY_MINUTES = 60   # no buying in the last hour (a full horizon must fit before the close)
MOMENTUM_FLAT_MINUTES = 25       # sell everything in the last 25 minutes: never hold overnight
MOMENTUM_EXPLORE = 0.5
MOMENTUM_HALF_LIFE_RUNS = 520    # old lessons count half after ~20 trading days of 15-minute runs

# --- Monthly momentum bot (monthly_bot.py, momentum.py) ----------------------
MONTHLY_BUDGET = 1000.0         # money (account currency) the monthly bot manages
MONTHLY_POSITIONS = 10          # the S&P 500 stocks with the best 12-month return

# --- Learning bot (learning_bot.py, learning_core.py) ---------------------
# Insider + momentum stocks, predicted over the next week, swapped whenever a
# better one is expected to beat a holding by more than the cost of switching.
LEARNING_BUDGET = 1000.0        # money (account currency) the learning bot manages
LEARNING_POSITIONS = 5          # stocks held at most (equal slices of the bot's equity)
LEARNING_HORIZON_DAYS = 5       # trading days each prediction covers (and the learning delay)
LEARNING_UNIVERSE_DAYS = 30     # stocks with insider buys filed this recently are candidates
LEARNING_MIN_PRICE = 5.0        # today's price in USD (not the insider's purchase price)
LEARNING_MIN_DOLLAR_VOLUME = 2_000_000  # 20-day average $ traded per day: avoids thin, costly stocks
LEARNING_MIN_EDGE = 0.0025      # extra expected gain demanded on top of trading costs
LEARNING_MAX_SWAPS_PER_DAY = 3  # caps trading costs on a noisy day
LEARNING_STOP_PCT = 0.10        # sell at -10% from the buy price, checked every run
LEARNING_EXPLORE = 0.0          # random draw around the weights; 0.5 meant ~450 trades a year and heavy losses
LEARNING_USE_LEARNED = False    # learned weights did worse than the starting ones; it still learns in the background
LEARNING_FREE_DAYS = 5          # holding this many trading days costs nothing...
LEARNING_PENALTY_PER_DAY = 0.0005  # ...after that, each extra day lowers a holding's score by 0.05%
LEARNING_HALF_LIFE_DAYS = 250   # old lessons count half after this many trading days
LEARNING_MARKET_DRIFT = 0.0015  # S&P 500's usual return over the horizon (~8%/yr), for stock-vs-cash

# --- Costs (used by the backtest) -----------------------------------------
FX_FEE_PCT = 0.0015             # Trading 212 EUR<->USD conversion, each side
SLIPPAGE_PCT = 0.0010           # market-order slippage, each side
