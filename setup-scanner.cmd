@echo off
setlocal
cd /d "%~dp0"
if not defined RIDGEVISION_FUTRONIC_DIR set "RIDGEVISION_FUTRONIC_DIR=%USERPROFILE%\Downloads\ftrScanApiEx_v4.5\ftrScanApiEx_v4.5"
if not exist "%RIDGEVISION_FUTRONIC_DIR%\ftrScanAPI.dll" (
  echo Set RIDGEVISION_FUTRONIC_DIR to the folder containing Futronic ScanAPI 13.12.5231.2079.
  exit /b 1
)
if not exist ".scanner-runtime\python.exe" (
  python backend\windows\install_runtime.py
  if errorlevel 1 exit /b 1
)
.scanner-runtime\python.exe -I backend\windows\futronic_capture.py "%RIDGEVISION_FUTRONIC_DIR%\ftrScanAPI.dll" probe
if errorlevel 5 (
  echo Expected the signed x86 Futronic ScanAPI 13.12.5231.2079 DLL.
  exit /b 1
)
if errorlevel 3 goto failed
if errorlevel 2 (
  echo Runtime ready. Connect the FS88H, check its USB driver and close other scanner apps.
  exit /b 2
)
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not initialize the scanner. Check its driver and the 32-bit SDK.
exit /b 1
