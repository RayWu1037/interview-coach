"""Interview Coach：本地面试练习助手。

运行：python app.py  然后浏览器打开 http://127.0.0.1:8765
"""
import asyncio
import json
import queue
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import prompts
from asr import ASR
from audio import AudioEngine
from llm import LLM
from profile_loader import load_profile

BASE = Path(__file__).resolve().parent
CFG_PATH = BASE / "config.yaml"
if not CFG_PATH.exists():
    CFG_PATH = BASE / "config.example.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
HISTORY_DIR = BASE / "history"
HISTORY_DIR.mkdir(exist_ok=True)



class State:
    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.asr = ASR(CFG.get("asr", {}))
        self.asr_status = "loading"
        self.llm = LLM(CFG.get("llm", {}))
        self.profile = load_profile(CFG.get("profile", {}), BASE)
        self.seg_q: queue.Queue = queue.Queue()
        self.audio = AudioEngine(CFG.get("audio", {}), self.on_segment, self.on_audio_error)
        self.qa_history: list[tuple[str, str]] = []  # (question, answer)
        self.last_question = ""
        self.last_answer = ""
        self.practice_question = ""
        self.asked: list[str] = []
        self.busy = False

    # ---- 线程 -> 前端 ----
    def emit(self, msg: dict):
        if self.loop:
            asyncio.run_coroutine_threadsafe(self.broadcast(msg), self.loop)

    async def broadcast(self, msg: dict):
        data = json.dumps(msg, ensure_ascii=False)
        for ws in list(self.clients):
            try:
                await ws.send_text(data)
            except Exception:
                self.clients.discard(ws)

    def status(self) -> dict:
        return {
            "type": "status",
            "asr": self.asr_status,
            "live": self.audio.live,
            "recording": self.audio.recording,
            "busy": self.busy,
            "model": CFG.get("llm", {}).get("model"),
            "profile": {k: len(v) for k, v in self.profile.items()},
        }

    def on_segment(self, source, audio):
        self.seg_q.put((source, audio))

    def on_audio_error(self, source, err):
        name = "系统声音" if source == "system" else "麦克风"
        self.emit({"type": "error", "msg": f"{name}采集失败：{err}"})

    def asr_worker(self):
        try:
            dev = self.asr.load()
            self.asr_status = f"ready ({dev})"
        except Exception as e:
            self.asr_status = "failed"
            self.emit({"type": "error", "msg": str(e)})
        self.emit(self.status())
        while True:
            source, audio = self.seg_q.get()
            text = self.asr.transcribe(audio)
            if text:
                self.emit({"type": "transcript", "source": source, "text": text,
                           "time": datetime.now().strftime("%H:%M:%S")})


S = State()


@asynccontextmanager
async def lifespan(_app):
    S.loop = asyncio.get_running_loop()
    threading.Thread(target=S.asr_worker, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


def save_history(record: dict):
    record["time"] = datetime.now().isoformat(timespec="seconds")
    path = HISTORY_DIR / f"{datetime.now():%Y-%m-%d}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def stream_to_clients(messages, kind: str) -> str:
    """把 LLM 输出流式推给前端，kind = answer / feedback。"""
    out = []
    await S.broadcast({"type": f"{kind}_start"})
    try:
        async for delta in S.llm.stream(messages):
            out.append(delta)
            await S.broadcast({"type": f"{kind}_delta", "text": delta})
    except Exception as e:
        await S.broadcast({"type": "error", "msg": f"模型调用失败：{type(e).__name__}: {e}"})
    await S.broadcast({"type": f"{kind}_end"})
    return "".join(out)


async def run_exclusive(coro_fn, *args):
    if S.busy:
        await S.broadcast({"type": "error", "msg": "上一个请求还在生成中"})
        return
    S.busy = True
    try:
        # 每次都重新读简历/JD，改了文件不用重启；读失败的文件沿用上次读到的内容
        errors: dict = {}
        fresh = await asyncio.to_thread(load_profile, CFG.get("profile", {}), BASE, errors)
        for key in errors:
            fresh[key] = S.profile.get(key, "")
        S.profile = fresh
        if errors:
            await S.broadcast({"type": "error",
                               "msg": "资料读取失败，沿用上次内容：" + "；".join(errors.values())})
        await S.broadcast(S.status())
        await coro_fn(*args)
    finally:
        S.busy = False
        await S.broadcast(S.status())


LANG = CFG.get("language", {})
ANS_LANG = LANG.get("answer", "English")
FB_LANG = LANG.get("feedback", "Simplified Chinese")


async def do_answer(question: str, different: bool):
    question = question.strip()
    if not question:
        await S.broadcast({"type": "error", "msg": "先输入或说出一个问题"})
        return
    prev = S.last_answer if different and question == S.last_question else None
    msgs = prompts.answer_messages(S.profile, question, S.qa_history, ANS_LANG, prev)
    answer = await stream_to_clients(msgs, "answer")
    if answer:
        S.last_question, S.last_answer = question, answer
        S.qa_history.append((question, answer))
        save_history({"mode": "assist", "question": question, "answer": answer})


async def do_practice_question(category: str):
    msgs = prompts.question_messages(S.profile, category, S.asked, ANS_LANG)
    try:
        q = (await S.llm.complete(msgs, temperature=0.9)).strip().strip('"')
    except Exception as e:
        await S.broadcast({"type": "error", "msg": f"模型调用失败：{type(e).__name__}: {e}"})
        return
    S.practice_question = q
    S.asked.append(q)
    await S.broadcast({"type": "practice_question", "text": q, "category": category})


async def do_feedback(answer_text: str):
    if not S.practice_question:
        await S.broadcast({"type": "error", "msg": "先出一道题"})
        return
    msgs = prompts.feedback_messages(S.profile, S.practice_question, answer_text, ANS_LANG, FB_LANG)
    fb = await stream_to_clients(msgs, "feedback")
    save_history({"mode": "practice", "question": S.practice_question,
                  "my_answer": answer_text, "feedback": fb})


async def handle(ws: WebSocket, msg: dict):
    t = msg.get("type")
    if t == "live_start":
        S.audio.start_live()
    elif t == "live_stop":
        S.audio.stop_live()
    elif t == "answer":
        await run_exclusive(do_answer, msg.get("question", ""), bool(msg.get("different")))
    elif t == "clear_context":
        S.qa_history.clear()
        S.last_question = S.last_answer = ""
    elif t == "practice_next":
        await run_exclusive(do_practice_question, msg.get("category", "behavioral"))
    elif t == "practice_record_start":
        if S.asr_status.startswith("ready"):
            S.audio.start_recording()
        else:
            await ws.send_text(json.dumps({"type": "error", "msg": "语音模型还没加载好"}, ensure_ascii=False))
    elif t == "practice_record_stop":
        audio = S.audio.stop_recording()
        await S.broadcast(S.status())
        await S.broadcast({"type": "practice_transcribing"})
        text = await asyncio.to_thread(S.asr.transcribe, audio)
        await S.broadcast({"type": "practice_transcript", "text": text})
    elif t == "practice_submit":
        await run_exclusive(do_feedback, msg.get("text", ""))
    await S.broadcast(S.status())


@app.get("/")
async def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/categories")
async def categories():
    return CFG.get("practice", {}).get("categories", [])


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    S.clients.add(ws)
    await ws.send_text(json.dumps(S.status(), ensure_ascii=False))
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            asyncio.create_task(handle(ws, msg))
    except WebSocketDisconnect:
        S.clients.discard(ws)




if __name__ == "__main__":
    port = CFG.get("server", {}).get("port", 8765)
    if CFG.get("server", {}).get("open_browser", True):
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
