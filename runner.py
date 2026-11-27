"""Keeps all bots running during US market hours.

    python runner.py              # dry run loop: prints what each bot would do
    python runner.py --execute    # trades (on T212_ENV, demo by default)

- Insider bot: every INSIDER_EVERY_MIN minutes while the US market is open,
  so new filings are bought soon after they appear and the stop-loss is
  checked through the day.
- Learning bot: every pass too. Stop-loss every pass; once a day it learns
  and re-ranks; new insider filings and swaps through the day.
- Trend and momentum bots: once per day. Their rules decide on month-end
  closes, so checking them more often would only add noise and costs.

Starts waiting until the US open (9:30 New York time) and exits after the
close (16:00, or 13:00 on early-close days), so Task Scheduler can start it any
time before the open. Does nothing on US market holidays (market_hours.py).
Only one runner can run at a time (lock file in data/).
"""
import argparse
import os
import time
import traceback
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import config
import learning_bot
import live
import market_hours
import momentum_bot
import trend_bot

NY = ZoneInfo("America/New_York")
OPEN = dtime(9, 30)
INSIDER_EVERY_MIN = 15
LOCK = config.DATA_DIR / "runner.lock"


def say(msg: str):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def safely(name: str, fn):
    """One bot crashing (network error, rate limit...) must not stop the others."""
    try:
        say(f"--- {name} ---")
        fn()
    except SystemExit as e:
        say(f"{name} stopped: {e}")
    except Exception:
        say(f"{name} failed:\n{traceback.format_exc()}")


def process_alive(pid: int) -> bool:
    """Read-only check. (Never os.kill(pid, 0) here: on Windows that TERMINATES the process.)"""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
    k32.CloseHandle(handle)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def acquire_lock() -> bool:
    if LOCK.exists():
        try:
            if process_alive(int(LOCK.read_text())):
                return False
        except ValueError:
            pass  # stale lock from a crashed run
    LOCK.write_text(str(os.getpid()))
    return True


def check_connections():
    """Read-only: can this machine reach Trading 212, OpenInsider and Yahoo?"""
    from broker_t212 import Trading212
    from data_sources import fetch_openinsider
    s = Trading212().summary()
    say(f"Trading 212 {config.T212_ENV}: OK, account value {s['totalValue']} {s['currency']}")
    say(f"OpenInsider: OK, {len(fetch_openinsider(days_back=3))} purchases in the last 3 days")
    say(f"Yahoo: OK, QQQ last close {trend_bot.closes('QQQ', period='5d').iloc[-1]:.2f}")


def run_once(execute: bool):
    """One pass: monthly bots in the first ~45 minutes after the open (both are
    idempotent, so the extra passes are harmless), insider bot every pass."""
    now = datetime.now(NY)
    import portfolio
    hours = market_hours.session(now.date())
    if hours and now.time() >= hours[1]:
        import report
        safely("scoreboard", report.update)  # after the close: record today's values
        safely("portfolio page", portfolio.write)
        return
    if not hours or not (hours[0] <= now.time() < hours[1]):
        why = "holiday" if now.weekday() < 5 and not hours else "closed"
        say(f"US market {why} ({now:%a %H:%M} New York). Nothing to do.")
        return
    if now.time() < dtime(10, 15):
        safely("trend bot", lambda: trend_bot.run(execute))
        safely("momentum bot", lambda: momentum_bot.run(execute))
    safely("insider bot", lambda: live.run(execute))
    time.sleep(1)  # positions endpoint allows 1 call / second
    safely("learning bot", lambda: learning_bot.run(execute))
    time.sleep(1)
    safely("portfolio page", portfolio.write)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="actually place orders")
    ap.add_argument("--i-understand-this-is-real-money", dest="real_money", action="store_true")
    ap.add_argument("--once", action="store_true",
                    help="one pass and exit (for GitHub Actions, which starts it every 15 min)")
    ap.add_argument("--check", action="store_true", help="only test connections (read-only)")
    args = ap.parse_args()
    if args.check:
        check_connections()
        return
    if args.execute and config.T212_ENV == "live" and not args.real_money:
        raise SystemExit("T212_ENV=live: add --i-understand-this-is-real-money to trade real funds.")
    if args.once:
        run_once(args.execute)
        return
    if not acquire_lock():
        raise SystemExit("Another runner is already running.")

    try:
        now = datetime.now(NY)
        hours = market_hours.session(now.date())
        if not hours:
            say("US market closed today (weekend or holiday). Exiting.")
            return
        close = hours[1]
        if now.time() >= close:
            say("US market already closed today. Exiting.")
            return
        if now.time() < OPEN:
            wait = (datetime.combine(now.date(), OPEN, NY) - now).total_seconds()
            say(f"Waiting {wait / 60:.0f} min for the US open (9:30 New York)...")
            time.sleep(wait)

        safely("trend bot", lambda: trend_bot.run(args.execute))
        safely("momentum bot", lambda: momentum_bot.run(args.execute))
        while datetime.now(NY).time() < close:
            safely("insider bot", lambda: live.run(args.execute))
            time.sleep(1)
            safely("learning bot", lambda: learning_bot.run(args.execute))
            say(f"next insider and learning check in {INSIDER_EVERY_MIN} min")
            time.sleep(INSIDER_EVERY_MIN * 60)
        say("US market closed. Runner exiting.")
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
