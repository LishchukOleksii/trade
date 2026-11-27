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

# --- Trend bot (trend_bot.py) ----------------------------------------------
TREND_BUDGET = 1000.0           # money (account currency) the trend bot manages
TREND_SIGNAL = "QQQ"            # Yahoo symbol the 200-day rule is computed on (as in quant.py)
TREND_SMA_DAYS = 200
TREND_RISK_ON = ("SXRVd_EQ", "SXRV.DE")   # iShares NASDAQ 100 (Acc), Xetra, EUR
TREND_RISK_OFF = ("DBXTd_EQ", "XEON.DE")  # Xtrackers II EUR Overnight Rate Swap (Acc), Xetra, EUR

# --- Momentum bot (momentum_bot.py) ----------------------------------------
MOMENTUM_BUDGET = 1000.0        # money (account currency) the momentum bot manages
MOMENTUM_POSITIONS = 10         # hold the top N S&P 500 stocks by 12-1 month momentum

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
LEARNING_EXPLORE = 0.5          # how adventurous the random draws are (0 = always the best guess)
LEARNING_HALF_LIFE_DAYS = 250   # old lessons count half after this many trading days
LEARNING_MARKET_DRIFT = 0.0015  # S&P 500's usual return over the horizon (~8%/yr), for stock-vs-cash

# --- Costs (used by the backtest) -----------------------------------------
FX_FEE_PCT = 0.0015             # Trading 212 EUR<->USD conversion, each side
SLIPPAGE_PCT = 0.0010           # market-order slippage, each side
