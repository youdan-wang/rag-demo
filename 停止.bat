@echo off
chcp 936 >nul
echo 正在停止 8000 端口上的服务...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }"
echo 已执行。
timeout /t 2 >nul