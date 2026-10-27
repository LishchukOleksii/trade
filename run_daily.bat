@echo off
rem Started by Windows Task Scheduler on weekdays before the US open.
rem runner.py waits for 9:30 New York time, runs the trend and momentum bots once,
rem checks the insider bot every 15 minutes, and exits after the 16:00 close.
rem Output is appended to data\daily.log.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
"C:\Users\lishc\AppData\Local\Python\pythoncore-3.14-64\python.exe" runner.py --execute >> data\daily.log 2>&1
