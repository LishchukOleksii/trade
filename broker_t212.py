"""Minimal Trading 212 API client (https://docs.trading212.com).

Auth is HTTP Basic: API key as username, API secret as password.
Live trading supports market orders only; a negative quantity sells.
"""
import json
import math
import time
from datetime import datetime, timedelta

import requests

import config

BASE_URLS = {
    "demo": "https://demo.trading212.com/api/v0",
    "live": "https://live.trading212.com/api/v0",
}


class Trading212:
    def __init__(self, env: str = config.T212_ENV):
        if not (config.T212_API_KEY and config.T212_API_SECRET):
            raise SystemExit("Set T212_API_KEY and T212_API_SECRET in .env")
        if env not in BASE_URLS:
            raise SystemExit(f"T212_ENV must be 'demo' or 'live', got {env!r}")
        self.env = env
        self.base = BASE_URLS[env]
        self.s = requests.Session()
        self.s.auth = (config.T212_API_KEY, config.T212_API_SECRET)

    def _req(self, method: str, path: str, **kw):
        for attempt in range(5):
            r = self.s.request(method, self.base + path, timeout=30, **kw)
            if r.status_code == 429:  # rate limited: wait until the window resets
                reset = float(r.headers.get("x-ratelimit-reset", time.time() + 5))
                time.sleep(max(1.0, reset - time.time()) + 0.5)
                continue
            if not r.ok:
                raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
            return r.json() if r.content else None
        raise RuntimeError(f"{method} {path}: still rate limited after retries")

    # --- Account ---------------------------------------------------------
    def summary(self) -> dict:
        """{'cash': {'availableToTrade': ..}, 'currency': 'EUR', 'totalValue': ..}"""
        return self._req("GET", "/equity/account/summary")

    def positions(self) -> list[dict]:
        return self._req("GET", "/equity/positions")

    # --- Instruments -------------------------------------------------------
    def instruments(self) -> list[dict]:
        """All tradable instruments, cached for a day (endpoint allows 1 call / 50 s)."""
        cache = config.DATA_DIR / "t212_instruments.json"
        if cache.exists() and datetime.fromtimestamp(cache.stat().st_mtime) > datetime.now() - timedelta(days=1):
            return json.loads(cache.read_text())
        data = self._req("GET", "/equity/metadata/instruments")
        cache.write_text(json.dumps(data))
        return data

    def us_ticker_map(self) -> dict[str, dict]:
        """Map plain US symbols ('AAPL') to Trading 212 instruments ('AAPL_US_EQ')."""
        out = {}
        for ins in self.instruments():
            if ins.get("type") != "STOCK" or ins.get("currencyCode") != "USD":
                continue
            t = ins["ticker"]
            if t.endswith("_US_EQ"):
                out[t[: -len("_US_EQ")].replace("_", ".")] = ins
            elif ins.get("shortName"):
                out.setdefault(ins["shortName"].upper(), ins)
        return out

    # --- Orders ------------------------------------------------------------
    def market_order(self, t212_ticker: str, quantity: float) -> dict:
        """Positive quantity buys, negative sells. Not idempotent: never blindly retry."""
        return self._req("POST", "/equity/orders/market",
                         json={"ticker": t212_ticker, "quantity": quantity, "extendedHours": False})

    def market_order_rounded(self, t212_ticker: str, quantity: float) -> tuple[dict, float]:
        """Market order that rounds the quantity DOWN until the instrument accepts it.

        Each stock allows a different number of decimals in fractional shares.
        A rejected order (HTTP 400) is never placed, so retrying it is safe.
        """
        for decimals in range(4, -1, -1):
            q = math.floor(abs(quantity) * 10**decimals) / 10**decimals
            if q == 0:
                break
            q = math.copysign(q, quantity)
            try:
                return self.market_order(t212_ticker, q), q
            except RuntimeError as e:
                if "quantity-precision" not in str(e):
                    raise
        raise RuntimeError(f"{t212_ticker}: no accepted quantity precision for {quantity}")
