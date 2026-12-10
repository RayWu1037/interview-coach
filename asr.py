"""本地语音转写：faster-whisper。"""
import os
import sys
import threading
from pathlib import Path

import numpy as np

# Windows：pip 装的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 的 DLL 不在默认搜索路径，手动加上
if sys.platform == "win32":
    for _bin in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
        os.add_dll_directory(str(_bin))
        os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")


class ASR:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.device = None
        self.lock = threading.Lock()

    def load(self):
        from faster_whisper import WhisperModel

        name = self.cfg.get("model", "small.en")
        want = self.cfg.get("device", "auto")
        tries = ["cuda", "cpu"] if want == "auto" else [want]
        last_err = None
        for dev in tries:
            compute = self.cfg.get("compute_type", "auto")
            if compute == "auto":
                compute = "float16" if dev == "cuda" else "int8"
            try:
                m = WhisperModel(name, device=dev, compute_type=compute)
                # 预热一次：CUDA 缺 cuBLAS/cuDNN 时在这里就会报错，自动退回 CPU
                list(m.transcribe(np.zeros(16000, np.float32), language=self.cfg.get("language"))[0])
                self.model, self.device = m, f"{dev}/{compute}"
                return self.device
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Whisper 模型加载失败: {last_err}")

    def transcribe(self, audio: np.ndarray) -> str:
        if self.model is None or len(audio) < 1600:
            return ""
        with self.lock:
            segments, _ = self.model.transcribe(
                audio,
                language=self.cfg.get("language") or None,
                beam_size=self.cfg.get("beam_size", 5),
                vad_filter=True,
                initial_prompt=self.cfg.get("hint_words") or None,
                condition_on_previous_text=False,
            )
            return " ".join(s.text.strip() for s in segments).strip()
