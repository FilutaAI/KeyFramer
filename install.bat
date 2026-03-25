@echo off
setlocal

set "PYTHON_EXE="
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$versions = & py -0p 2>$null; $candidates = foreach ($line in $versions) { if ($line -match '^\s*-V:(\d+)\.(\d+)\s+\*?\s+(.+\.exe)\s*$') { [pscustomobject]@{ Major=[int]$matches[1]; Minor=[int]$matches[2]; Path=$matches[3] } } }; $selected = $candidates | Where-Object { $_.Major -eq 3 -and $_.Minor -ge 13 } | Sort-Object Major, Minor -Descending | Select-Object -First 1; if ($selected) { $selected.Path }"`) do set "PYTHON_EXE=%%I"

if not defined PYTHON_EXE (
    echo Python 3.13 or newer was not found through the Windows py launcher.
    echo Install Python 3.13+ and try again.
    exit /b 1
)

echo Using Python: %PYTHON_EXE%

if exist VENV rmdir /s /q VENV
"%PYTHON_EXE%" -m venv VENV
if errorlevel 1 exit /b %errorlevel%

call VENV\Scripts\activate.bat
if errorlevel 1 exit /b %errorlevel%

python -m pip install wheel
if errorlevel 1 exit /b %errorlevel%

python -m pip install -r requirements.txt
if errorlevel 1 exit /b %errorlevel%
