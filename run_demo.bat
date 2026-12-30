@echo off
setlocal EnableExtensions
rem ======================================================================
rem  Two-robot demo, ONE WINDOW, fixed iTHOR kitchen (details: demo\DEMO.md).
rem  Runs through WSL2 Ubuntu-22.04. Change the settings here.
rem  FLOORPLAN must be the SAME for learning, rehearsal and the demo (Robot 1's map and the LLM recording depend on it).
rem ======================================================================
set "DISTRO=Ubuntu-22.04"
set "VENV=~/procthor-env/bin/activate"
set "FLOORPLAN=25"
rem --fast N: while a program runs, render a frame every N steps (1 = normal speed, 2-4 = fast)
set "FAST=--fast 3"
rem Unity render resolution + quality (low = fast)
set "RES=--res 640x360 --quality VeryLow"
rem Window: empty = full screen (for the projector). Example: set "WIN=--windowed --win 1600x900"
set "WIN="
set "HERE=%~dp0."
set "RUN=source %VENV% && python demo_duo.py --floorplan %FLOORPLAN% %FAST% %RES% %WIN%"

:menu
cls
echo.
echo   ROBOT DEMO    scene: iTHOR FloorPlan%FLOORPLAN%  (fixed, not procedural)
echo   ------------------------------------------------------------------
echo    1  Scan kitchens          FloorPlan1-30; suitable ones end with OK
echo    2  Teach Robot 1 house    exploration ends, memory is saved, then close with F10
echo    3  REHEARSAL (record LLM) type the scenarios; LLM programs are saved to demo\llm_cache.json
echo    4  DEMO (classroom)       recorded programs are replayed as is
echo    5  DEMO, live LLM         no recording is used
echo    0  Quit
echo.
if not exist "%~dp0.env" echo   WARNING: no .env - LLM is off, the rule-based fallback runs.
if not exist "%~dp0demo\memory\home_FloorPlan%FLOORPLAN%.npz" echo   WARNING: no Robot 1 memory - run 2 first.
if not exist "%~dp0demo\llm_cache.json" echo   WARNING: no LLM recording - 4 falls back to the live LLM in class; rehearse with 3 first.
echo.
set "CH="
set /p "CH=  Choice: "
if "%CH%"=="1" goto scan
if "%CH%"=="2" goto learn
if "%CH%"=="3" goto record
if "%CH%"=="4" goto demo
if "%CH%"=="5" goto live
if "%CH%"=="0" goto :eof
goto menu

:scan
wsl -d %DISTRO% --cd "%HERE%" -- bash -lc "source %VENV% && python demo_duo.py --scan"
pause
goto menu

:learn
wsl -d %DISTRO% --cd "%HERE%" -- bash -lc "%RUN% --learn"
pause
goto menu

:record
wsl -d %DISTRO% --cd "%HERE%" -- bash -lc "%RUN% --llm record"
pause
goto menu

:demo
wsl -d %DISTRO% --cd "%HERE%" -- bash -lc "%RUN% --llm replay"
pause
goto menu

:live
wsl -d %DISTRO% --cd "%HERE%" -- bash -lc "%RUN% --llm live"
pause
goto menu
