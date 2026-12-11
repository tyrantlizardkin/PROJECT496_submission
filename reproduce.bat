@echo off
rem PROJECT496: reproduces the results (READ_ME_FIRST.pdf, pages 7 and 8).
rem     reproduce.bat               redraws every report and slide figure
rem                                 from the shipped logs and CSVs
rem     reproduce.bat evals quick   races the four game bots again and
rem                                 prints them next to the shipped numbers
rem     reproduce.bat evals full    the same for every final bot, then
rem                                 redraws the evaluation figures from it
rem     reproduce.bat tests         runs the reproducibility checks
rem Reruns write to python\eval\rerun\ and never replace the shipped CSVs.
setlocal
cd /d "%~dp0python"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run setup_python.bat first.
  goto :failed
)
if "%~1"=="" goto :figures
if /i "%~1"=="tests" goto :tests
if /i "%~1"=="evals" if /i "%~2"=="quick" goto :quick
if /i "%~1"=="evals" if /i "%~2"=="full" goto :full
echo Usage: reproduce.bat [evals quick ^| evals full ^| tests]
goto :failed

:figures
echo Redrawing the slide figures into docs\presentation\figures ...
"%PY%" -W ignore ..\docs\presentation\figures\make_figures.py >nul || goto :failed
echo Redrawing the report figures into docs\report\figures ...
"%PY%" -W ignore ..\docs\report\make_report_figures.py || goto :failed
echo.
echo Done. The numbers the slides quote are in docs\presentation\figures\stats.json.
goto :done

:tests
"%PY%" -m pytest -q -p no:cacheprovider || goto :failed
goto :done

:quick
"%PY%" -m kart496.final_evals --quick || goto :failed
goto :done

:full
"%PY%" -m kart496.final_evals || goto :failed
echo.
echo Redrawing the evaluation figures from the rerun into python\eval\rerun\figures ...
set "KART496_EVAL=%CD%\eval\rerun"
set "KART496_FIGURES=%CD%\eval\rerun\figures"
"%PY%" -W ignore ..\docs\presentation\figures\make_figures.py || goto :failed
"%PY%" -W ignore ..\docs\report\make_report_figures.py || goto :failed
goto :done

:done
echo.
pause
exit /b 0

:failed
echo.
pause
exit /b 1
