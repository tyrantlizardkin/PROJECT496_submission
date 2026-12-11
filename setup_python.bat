@echo off
rem PROJECT496: one-time Python setup (READ_ME_FIRST.pdf, page 7).
rem Makes python\.venv with Python 3.10 and installs the exact package
rem versions in python\requirements.txt, then the kart496 package itself.
rem It needs the internet. Running it again is safe.
setlocal
cd /d "%~dp0python"

rem ML-Agents 1.1.0 runs only on Python 3.10: find it with the py launcher,
rem or as plain "python" if that is 3.10
set "PY310="
py -3.10 -c "import sys" >nul 2>&1 && set "PY310=py -3.10"
if not defined PY310 (
  python -c "import sys; sys.exit(sys.version_info[:2] != (3, 10))" >nul 2>&1 && set "PY310=python"
)
if not defined PY310 (
  echo Python 3.10 was not found. ML-Agents 1.1.0 runs only on Python 3.10.
  echo Install the "Windows installer (64-bit)" from
  echo     https://www.python.org/downloads/release/python-31011/
  echo then run setup_python.bat again.
  goto :failed
)

if not exist ".venv\Scripts\python.exe" (
  echo Making python\.venv with %PY310% ...
  %PY310% -m venv .venv || goto :failed
)
set "VENV=.venv\Scripts\python.exe"
echo Installing the packages; this takes a few minutes ...
"%VENV%" -m pip install --upgrade pip || goto :failed
"%VENV%" -m pip install -r requirements.txt || goto :failed
"%VENV%" -m pip install -e . || goto :failed

echo.
echo Setup done. Next: reproduce.bat (figures), "reproduce.bat tests",
echo or "reproduce.bat evals quick".
pause
exit /b 0

:failed
echo.
echo Setup did not finish; the messages above say why.
pause
exit /b 1
