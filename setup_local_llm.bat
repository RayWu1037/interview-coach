@echo off
chcp 65001 >nul
cd /d "%~dp0"
where ollama >nul 2>nul || (echo 先安装 Ollama：https://ollama.com/download & pause & exit /b 1)
echo 下载无审查版 Qwen3 8B（约 5 GB）...
ollama pull huihui_ai/qwen3-abliterated:8b || goto :err
ollama create interview-coach-llm -f Modelfile || goto :err
echo 完成。config.yaml 里 model 填 interview-coach-llm 即可。
pause
exit /b

:err
echo 失败，请把上面的报错发给我。
pause
