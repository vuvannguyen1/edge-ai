@echo off
rem Mo Studio vong lap OV7670. Cach dung: nhap dup file nay, hoac  pipeline\loop\start_studio.bat 192.168.1.9
rem (doi IP neu board nhan IP khac sau khi bat lai; doi duoc ca tren giao dien, o "Board" -> Dat)
set IP=%1
if "%IP%"=="" set IP=172.20.10.3
cd /d "%~dp0..\.."
rem mo trinh duyet sau 3 s (cho server khoi dong xong)
start "" /b cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8765"
.venv-torch\Scripts\python.exe pipeline\loop\studio.py --board http://%IP%
pause
