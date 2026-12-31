@echo off
chcp 936 >nul
cd /d %~dp0
title 填写大模型 API Key

echo 直接回车表示使用括号里的默认值。
echo.
set /p KEY=1) API Key（例如 sk-xxxx）:
set /p BASE=2) 接口地址（回车用 https://api.deepseek.com/v1）:
if "%BASE%"=="" set BASE=https://api.deepseek.com/v1
set /p MODEL=3) 模型名（回车用 deepseek-flash）:
if "%MODEL%"=="" set MODEL=deepseek-flash

if "%KEY%"=="" (
  echo 没有输入 API Key，已取消。
  pause
  exit /b
)

.venv\Scripts\python.exe app\set_key.py "%KEY%" "%BASE%" "%MODEL%"
echo.
echo 写好了，双击 启动.bat 重启服务即可提问。
pause