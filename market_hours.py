"""US stock market (NYSE/Nasdaq) trading days and hours, without any download.

    session(date) -> (open, close) in New York time, or None when the market is shut

Holiday rules as published by NYSE: New Year's Day, Martin Luther King Jr. Day,
Washington's Birthday, Good Friday, Memorial Day, Juneteenth, Independence
Day, Labor Day, Thanksgiving, Christmas. A holiday on a Saturday is taken on
the Friday before (except New Year's Day), one on a Sunday on the Monday after.
Early closes at 13:00: the day before Independence Day, the day after
Thanksgiving, Christmas Eve. One-off closures (e.g. a national day of
mourning) are not predictable and not included.
"""
from datetime import date, time, timedelta

OPEN, CLOSE, EARLY_CLOSE = time(9, 30), time(16, 0), time(13, 0)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th given weekday (Mon=0) of a month; n=-1 for the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def holidays(year: int) -> set[date]:
    out = {
        _nth_weekday(year, 1, 0, 3),               # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),               # Washington's Birthday
        _easter(year) - timedelta(days=2),         # Good Friday
        _nth_weekday(year, 5, 0, -1),              # Memorial Day
        _observed(date(year, 7, 4)),               # Independence Day
        _nth_weekday(year, 9, 0, 1),               # Labor Day
        _nth_weekday(year, 11, 3, 4),              # Thanksgiving
        _observed(date(year, 12, 25)),             # Christmas
    }
    if year >= 2022:
        out.add(_observed(date(year, 6, 19)))      # Juneteenth
    ny = date(year, 1, 1)
    if ny.weekday() != 5:                          # on a Saturday it is simply not observed
        out.add(_observed(ny))
    return out


def early_close(d: date) -> bool:
    if d in holidays(d.year) or d.weekday() >= 5:
        return False
    return (d == date(d.year, 7, 3)
            or d == _nth_weekday(d.year, 11, 3, 4) + timedelta(days=1)
            or d == date(d.year, 12, 24))


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year)


def session(d: date) -> tuple[time, time] | None:
    """(open, close) New York time, or None if the market is closed all day."""
    if not is_trading_day(d):
        return None
    return OPEN, EARLY_CLOSE if early_close(d) else CLOSE
