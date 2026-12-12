@echo off
chcp 65001 >nul
cd /d %~dp0
rem 在 Windows 上本地打 exe：生成 dist\RELIC-Sandbox\RELIC-Sandbox.exe
if not exist .venv ( python -m venv .venv || (echo 没找到 Python & pause & exit /b) )
.venv\Scripts\python -m pip install -q -r requirements.txt pyinstaller
.venv\Scripts\pyinstaller --noconfirm relic_sandbox.spec
xcopy /e /i /y data\config.example dist\RELIC-Sandbox\data\config.example >nul
copy /y data\README.md dist\RELIC-Sandbox\data\ >nul
copy /y keys.env.example dist\RELIC-Sandbox\ >nul
echo.
echo 好了：dist\RELIC-Sandbox\RELIC-Sandbox.exe
echo 把你的 data\ 和 keys.env 放到 exe 旁边再双击。
pause
