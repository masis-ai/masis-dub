@echo off
setlocal EnableExtensions
title Dubber
set "DUBBER=%~dp0venv\Scripts\dubber.exe"

if "%~1"=="" (
  echo.
  echo  Drag a video file onto the Dubber icon to dub it,
  echo  or right-click a video ^> Send to ^> Dubber.
  echo.
  echo  In a terminal:  dubber VIDEO --lang es
  echo.
  "%DUBBER%" --help
  echo.
  pause
  exit /b
)

echo.
echo  Video: %~nx1
echo.
set "DLANG="
set /p "DLANG= Language to dub into (a code like es, fr, de, hy, ja): "
if not defined DLANG (
  echo  No language given.
  pause
  exit /b 1
)
set "DSTYLE="
set /p "DSTYLE= Wording style, e.g. simple words for small kids (Enter to skip): "
set "DRANGE="
set /p "DRANGE= Only part of it? start and end in seconds, e.g. 30 60 (Enter for all): "

set "ARGS=--lang %DLANG%"
if defined DRANGE for /f "tokens=1,2" %%a in ("%DRANGE%") do set "ARGS=%ARGS% --start %%a --end %%b"

echo.
if defined DSTYLE (
  "%DUBBER%" "%~1" %ARGS% --style "%DSTYLE%"
) else (
  "%DUBBER%" "%~1" %ARGS%
)
echo.
if errorlevel 1 (echo  Something went wrong; the lines above say what.) else (echo  Done. The dubbed video is next to the original.)
echo.
pause
