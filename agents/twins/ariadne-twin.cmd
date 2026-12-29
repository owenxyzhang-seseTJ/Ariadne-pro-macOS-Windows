@echo off
setlocal
set "KIT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "ARIADNE_CPU_THREADS=1"
set "PYTHONPATH=%KIT%native"
if not exist "%KIT%native\ariadne_xtal" set "PYTHONPATH=%KIT%..\..\windows\source\native\src"
if defined ARIADNE_PRO_PYTHON goto :execute
set "ARIADNE_PRO_PYTHON=%KIT%.venv\Scripts\python.exe"
if not exist "%ARIADNE_PRO_PYTHON%" (
  echo Run install_windows.ps1 or set ARIADNE_PRO_PYTHON to a Python 3.12 executable. 1>&2
  exit /b 2
)
:execute
"%ARIADNE_PRO_PYTHON%" "%KIT%cli.py" %*
exit /b %errorlevel%
