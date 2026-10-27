"""Show today's scored signals without touching any broker (no API keys needed).

    python signals_today.py
"""
import pandas as pd

import config
from data_sources import fetch_openinsider, fetch_quiver_congress
from signals import score_trades

insider = fetch_openinsider(days_back=config.MAX_SIGNAL_AGE_DAYS + 14)
sig = score_trades(insider, fetch_quiver_congress())
fresh_from = pd.Timestamp.now().normalize() - pd.Timedelta(days=config.MAX_SIGNAL_AGE_DAYS)
sig = sig[sig["filed"] >= fresh_from].sort_values("score", ascending=False)

pd.set_option("display.width", 200)
cols = ["filed", "ticker", "company", "score", "role", "size_pts", "conviction_pts",
        "cluster", "congress_pts", "value_usd", "who"]
print(f"{len(sig)} signals filed since {fresh_from.date()} "
      f"({(sig['score'] >= config.MIN_SCORE).sum()} at or above MIN_SCORE={config.MIN_SCORE})\n")
print(sig[cols].head(25).to_string(index=False))
