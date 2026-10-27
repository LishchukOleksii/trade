"""Download everything research.py needs: 4 years of filings, prices and sectors.

    python prepare_data.py        (slow the first time: Yahoo rate limits; reruns use the cache)
"""
import pandas as pd

import backtest as bt
from data_sources import fetch_sectors
from signals import score_trades

START = pd.Timestamp("2004-01-01")
DAYS = (pd.Timestamp.now().normalize() - START).days

raw = bt.load_history(DAYS, refresh=False)
print(f"{len(raw)} purchases {raw.filed.min():%Y-%m-%d} -> {raw.filed.max():%Y-%m-%d}")
tickers = sorted(set(score_trades(raw)["ticker"]) | {"SPY", "IWM"})
start = raw["filed"].min() - pd.Timedelta(days=400)  # a year of lookback for momentum features
prices = bt.load_prices(tickers, start, pd.Timestamp.now() + pd.Timedelta(days=1))
print(f"prices for {len(prices)}/{len(tickers)} tickers")
sectors = fetch_sectors(tickers)
print(sectors["sector"].value_counts().head(12).to_string())
