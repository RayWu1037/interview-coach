@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  echo 第一次运行：创建虚拟环境并安装依赖...
  rem 优先用 py 启动器：Windows 自带的 python 可能只是应用商店的占位程序
  py -3 -m venv .venv 2>nul || python -m venv .venv || goto :err
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || goto :err
)
if not exist config.yaml copy config.example.yaml config.yaml >nul
.venv\Scripts\python app.py
pause
exit /b

:err
echo 安装失败，请把上面的报错发给我。
pause
