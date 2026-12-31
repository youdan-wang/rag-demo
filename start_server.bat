@echo off
chcp 936 >nul
cd /d %~dp0
title 企业知识库问答 RAG Demo

set HF_ENDPOINT=https://hf-mirror.com
set HF_HOME=%~dp0models\hf_cache
set RAG_EMBEDDING_MODE=auto

echo 正在启动服务，几秒后浏览器会自动打开...
echo 地址：http://localhost:8000
start "" cmd /c "timeout /t 6 >nul && start http://localhost:8000"

.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

echo.
echo 服务已停止，按任意键关闭窗口。
pause >nul