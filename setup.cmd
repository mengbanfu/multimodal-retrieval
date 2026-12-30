@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -c "import sys;sys.exit(sys.version_info[:2] != (3,11))" >nul 2>&1
if errorlevel 1 goto fallback
py -3.11 -m venv .venv
if errorlevel 1 goto failed
goto install
:fallback
python -c "import sys;sys.exit(sys.version_info[:2] != (3,11))" >nul 2>&1
if errorlevel 1 goto nopython
python -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -c "import sys,struct;sys.exit(sys.version_info[:2] != (3,11) or struct.calcsize('P')!=8)"
if errorlevel 1 goto nopython
".venv\Scripts\python.exe" -m pip install --only-binary=:all: --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -X utf8 -m tools.doctor
if errorlevel 1 goto failed
echo [OK] Multimodal Retrieval environment is ready.
if not "%~1"=="--quiet" pause
exit /b 0
:nopython
echo Install 64-bit Python 3.11 with pip, then run setup.cmd in a fresh folder.
:failed
echo [FAIL] See errors above.
if not "%~1"=="--quiet" pause
exit /b 1
