@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 py -3.12 -m venv .venv
 if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --only-binary=:all: "numpy>=2.0,<3" "scikit-learn>=1.5,<2" "matplotlib>=3.9,<4"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u h002.py %*
if errorlevel 1 goto failed

exit /b 0
:failed
echo H002 failed. Check the error above. Requires Python 3.12 and internet on first run.
exit /b 1
