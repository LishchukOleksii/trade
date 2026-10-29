"""More predictive features from the asset-pricing literature, sampled at chosen dates.

All point-in-time: a value at date d uses only data up to d's close (SEC
figures only after their filing lag).

Price / volume (daily data):
    rev_1w          last week's return (weekly reversal)
    overnight_1m    sum of overnight returns (close -> next open), last month
    intraday_1m     sum of intraday returns (open -> close), last month
                    (Lou, Polk & Skouras 2019: the two parts behave differently)
    idio_vol_1m     volatility not explained by the market, last month (Ang et al. 2006)
    illiq_1m        Amihud illiquidity: average |return| per dollar traded (log)
    skew_1m         skewness of daily returns, last month
    abvol_1w        last week's volume vs the last 3 months (Gervais et al. 2001)
Industry (GICS sector, cross-sectional):
    ind_mom_6m      average 6-month momentum of the stock's sector (Moskowitz & Grinblatt 1999)
    ind_adj_rev_1m  stock's last-month return minus its sector's average (Da et al. 2014)
Seasonality:
    season          the stock's average return in the coming calendar month
                    in earlier years, at least 3 years (Heston & Sadka 2008)
Earnings (SEC quarterly filings, free):
    earn_growth     net income vs the same quarter a year earlier, divided by
                    total assets; used only 2 months after the quarter ends
                    (10-Q deadline 40-45 days)
"""
import json

import numpy as np
import pandas as pd

import config
from ml_features import _frame

NEW_PRICE = ["rev_1w", "overnight_1m", "intraday_1m", "idio_vol_1m", "illiq_1m", "skew_1m", "abvol_1w"]
NEW_INDUSTRY = ["ind_mom_6m", "ind_adj_rev_1m"]
NEW_SEASON = ["season"]
NEW_EARNINGS = ["earn_growth"]


def _prices(tickers):
    close, opn, vol = {}, {}, {}
    for t in tickers + ["SPY"]:
        f = config.DATA_DIR / "prices" / f"{t}.csv"
        if f.exists():
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            close[t], opn[t], vol[t] = d["Close"], d["Open"], d["Volume"]
    C = pd.DataFrame(close)
    days = C["SPY"].dropna().index
    return C.reindex(days), pd.DataFrame(opn).reindex(days), pd.DataFrame(vol).reindex(days)


def price_features(dates, tickers, sector: pd.Series) -> dict[str, pd.DataFrame]:
    C, O, V = _prices(tickers)
    m = C["SPY"].pct_change()
    S, O, V = C[tickers], O.reindex(columns=tickers), V.reindex(columns=tickers)
    R = S.pct_change(fill_method=None)
    lo = np.log(S)
    overnight = np.log(O) - lo.shift(1)
    intraday = lo - np.log(O)
    cov = R.mul(m, axis=0).rolling(126).mean() - R.rolling(126).mean().mul(m.rolling(126).mean(), axis=0)
    beta = cov.div(m.rolling(126).var(ddof=0), axis=0)
    resid = R - beta.mul(m, axis=0)
    dollar = (S * V).replace(0, np.nan)

    f = {
        "rev_1w": S / S.shift(5) - 1,
        "overnight_1m": overnight.rolling(21).sum(),
        "intraday_1m": intraday.rolling(21).sum(),
        "idio_vol_1m": resid.rolling(21).std(),
        "illiq_1m": np.log((R.abs() / dollar).rolling(21).mean() * 1e9),
        "skew_1m": R.rolling(21).skew(),
        "abvol_1w": V.rolling(5).mean() / V.rolling(63).mean(),
    }
    out = {k: v.reindex(dates) for k, v in f.items()}

    # Industry features, computed across stocks at each date.
    mom6 = (S.shift(21) / S.shift(126) - 1).reindex(dates)
    mom1 = (S / S.shift(21) - 1).reindex(dates)
    sec = sector.reindex(tickers)
    ind_mom = mom6.T.groupby(sec).transform("mean").T
    ind_rev = mom1.T.groupby(sec).transform("mean").T
    out["ind_mom_6m"] = ind_mom
    out["ind_adj_rev_1m"] = mom1 - ind_rev

    # Seasonality: average return in the upcoming calendar month in previous years.
    month_end = S.groupby(S.index.to_period("M")).last()
    mret = month_end / month_end.shift(1) - 1                    # index: Period('YYYY-MM')
    season = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    for d in dates:
        target = (pd.Timestamp(d) + pd.Timedelta(days=7)).to_period("M")
        past = mret[(mret.index.month == target.month) & (mret.index < target)]
        if len(past) >= 3:
            season.loc[d] = past.iloc[-10:].mean().values      # up to 10 earlier years
    out["season"] = season
    return out


def earnings_features(dates, tickers) -> dict[str, pd.DataFrame]:
    sec = json.loads((config.DATA_DIR / "sec_company_tickers.json").read_text())
    cik_to_ticker = {v["cik_str"]: v["ticker"].upper().replace(".", "-") for v in sec.values()}
    first, last = pd.Timestamp(dates[0]).year - 2, pd.Timestamp(dates[-1]).year
    q = {}
    for y in range(first, last + 1):
        for k in range(1, 5):
            ni = _frame("NetIncomeLoss", f"CY{y}Q{k}")
            assets = _frame("Assets", f"CY{y}Q{k}I")
            df = pd.DataFrame({"ni": ni, "assets": assets}).rename(index=cik_to_ticker)
            q[(y, k)] = df[~df.index.duplicated()].reindex(tickers)
    out = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    for d in dates:
        d = pd.Timestamp(d)
        # Latest quarter that ended at least 2 months before d.
        cutoff = d - pd.DateOffset(months=2)
        ref = cutoff.to_period("Q")
        if ref.end_time > cutoff:
            ref -= 1
        y, k = ref.year, ref.quarter
        cur, prev = q.get((y, k)), q.get((y - 1, k))
        if cur is None or prev is None:
            continue
        out.loc[d] = ((cur["ni"] - prev["ni"]) / cur["assets"]).values
    return {"earn_growth": out}
