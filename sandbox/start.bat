@echo off
chcp 65001 >nul
cd /d %~dp0
if not exist .venv (
  echo 第一次运行：建虚拟环境、装依赖……
  python -m venv .venv || (echo 没找到 Python，先装 Python 3.11 以上 & pause & exit /b)
  .venv\Scripts\python -m pip install -q -r requirements.txt
)
if not exist keys.env (
  copy keys.env.example keys.env >nul
  echo 已经生成 keys.env，用记事本打开填 key，填完再双击我一次。
  notepad keys.env
  pause
  exit /b
)
.venv\Scripts\python -m sandbox.server %*
pause
