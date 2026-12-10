# Interview Coach

本地运行的面试练习助手。转写用 faster-whisper 在本机做，答案和点评用任意 OpenAI 兼容的模型接口（OpenAI、Claude、Ollama、DeepSeek）。

## 两个模式

- **模拟面试**：按类别出题（行为面、简历深挖、概率、随机微积分、Python……），可朗读题目。你口头作答，程序转写后给出评分、问题、改进版参考答案和可能的追问。
- **问答助手**：同时监听系统声音（对方）和麦克风（你）。对方的话自动填进「当前问题」，按 Ctrl+Enter 生成参考答案。适合和朋友语音模拟面试、看面试视频，或复盘录音。

所有问答记录保存在 `history/日期.jsonl`。

## 第一次使用

1. 把简历放到 `profile/resume.pdf`，JD 粘贴到 `profile/job.md`，补充经历写到 `profile/notes.md`。
2. 默认用本地模型：装好 [Ollama](https://ollama.com/download) 后双击 `setup_local_llm.bat`，
   会下载无审查版 Qwen3 8B（`huihui_ai/qwen3-abliterated:8b`，约 5 GB）并建好 `interview-coach-llm`（8K 上下文）。
   8 GB 显存的显卡建议让 Ollama 用 8-bit KV 缓存，8K 上下文才能全放进显卡（设完重启 Ollama）：
   `setx OLLAMA_FLASH_ATTENTION 1` 和 `setx OLLAMA_KV_CACHE_TYPE q8_0`。
   想改用云端模型：在 `config.yaml` 里换 `base_url` / `model`，删掉 `extra_body`，
   再设置 API key 环境变量，例如 `setx OPENAI_API_KEY "sk-..."`（设置完重开终端）。
3. 双击 `run.bat`。第一次会创建 `.venv` 并安装依赖，然后自动打开 http://127.0.0.1:8765 。
   第一次启动还会下载 Whisper 模型（small.en 约 500 MB），状态栏显示 `ready` 后才能录音。

## 配置（config.yaml）

- `llm`：接口地址、key 所在的环境变量名、模型名。
- `asr.model`：`small.en` 是速度和准确率的折中；电脑有 NVIDIA 显卡可以用 `medium.en` 或 `large-v3`。
  显卡用不了时（缺 CUDA 库）会自动退回 CPU。
- `asr.hint_words`：专业词列表，能减少听错。
- `audio.silence_seconds`：静音多久算一句话结束；对方说话停顿多就调大。
- `practice.categories`：出题类别，可以随意增删。

简历、JD、笔记每次生成前都会重新读取，改完直接用，不用重启。改 `config.yaml` 需要重启。

## 文件结构

```
app.py             服务端（FastAPI + WebSocket）
audio.py           麦克风 / 系统声音采集，按静音断句
asr.py             faster-whisper 转写
llm.py             OpenAI 兼容的流式调用
prompts.py         出题 / 答案 / 点评的提示词
profile_loader.py  读取简历 PDF、JD、笔记
static/index.html  界面（Markdown + KaTeX 公式）
```
