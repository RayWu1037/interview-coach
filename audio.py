"""音频采集（麦克风 + 系统声音）与基于能量的断句。

Windows 上用 pyaudiowpatch 的 WASAPI loopback 录系统声音。
"""
import threading
import time
from collections import deque

import numpy as np

SR = 16000  # whisper 需要 16 kHz 单声道 float32

# PortAudio 的初始化/终止不是线程安全的：两个采集线程同时 PyAudio() 会直接访问冲突崩溃。
# 所以全进程共用一个 PyAudio 实例（引用计数），初始化、开关流、终止都在这把锁里做。
_PA_LOCK = threading.Lock()
_pa = None
_pa_refs = 0


def _pa_acquire(pyaudio):
    global _pa, _pa_refs
    with _PA_LOCK:
        if _pa is None:
            _pa = pyaudio.PyAudio()
        _pa_refs += 1
        return _pa


def _pa_release():
    global _pa, _pa_refs
    with _PA_LOCK:
        _pa_refs -= 1
        if _pa_refs <= 0 and _pa is not None:
            _pa.terminate()
            _pa, _pa_refs = None, 0


def to_mono_16k(data: bytes, channels: int, rate: int) -> np.ndarray:
    a = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        a = a[: len(a) - len(a) % channels].reshape(-1, channels).mean(axis=1)
    if rate != SR and len(a) > 1:
        n = int(round(len(a) * SR / rate))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    return a


class AudioSource(threading.Thread):
    """持续读取一个设备，把 16 kHz 单声道块交给 callback(source, chunk)。"""

    def __init__(self, source: str, callback, on_error=None):
        super().__init__(daemon=True, name=f"audio-{source}")
        self.source = source  # "mic" 或 "system"
        self.callback = callback
        self.on_error = on_error
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            if self.on_error:
                self.on_error(self.source, "未安装 pyaudiowpatch（仅支持 Windows）")
            return
        try:
            p = _pa_acquire(pyaudio)
        except Exception as e:
            if self.on_error:
                self.on_error(self.source, f"{type(e).__name__}: {e}")
            return
        stream = None
        try:
            with _PA_LOCK:
                if self.source == "system":
                    dev = p.get_default_wasapi_loopback()
                else:
                    dev = p.get_default_input_device_info()
                ch = max(1, int(dev["maxInputChannels"]))
                rate = int(dev["defaultSampleRate"])
                frames = int(rate * 0.1)
                stream = p.open(format=pyaudio.paInt16, channels=ch, rate=rate, input=True,
                                input_device_index=dev["index"], frames_per_buffer=frames)
            while not self._stop.is_set():
                # loopback 在没有声音播放时 read 会阻塞，所以先查可读量
                if stream.get_read_available() < frames:
                    time.sleep(0.02)
                    continue
                data = stream.read(frames, exception_on_overflow=False)
                self.callback(self.source, to_mono_16k(data, ch, rate))
        except Exception as e:  # 设备不可用等
            if self.on_error:
                self.on_error(self.source, f"{type(e).__name__}: {e}")
        finally:
            if stream is not None:
                try:
                    with _PA_LOCK:
                        stream.stop_stream()
                        stream.close()
                except Exception:
                    pass
            _pa_release()


class Segmenter:
    """按能量把连续音频切成一句一句。静音超过 silence_s 就结束一句。

    用墙钟时间判断静音（tick() 定时调用），因为系统声音没播放时根本不会有数据进来。
    """

    def __init__(self, source, on_segment, silence_s=0.8, min_speech_s=0.6,
                 max_s=30.0, threshold_mult=3.0):
        self.source = source
        self.on_segment = on_segment
        self.silence_s = silence_s
        self.min_speech_s = min_speech_s
        self.max_s = max_s
        self.mult = threshold_mult
        self.noise = 0.005
        self.lock = threading.Lock()
        self._reset()
        self.pre = deque(maxlen=3)  # 句首前 0.3 秒，避免吞掉第一个音节

    def _reset(self):
        self.buf = []
        self.n = 0
        self.speech_n = 0
        self.in_speech = False
        self.last_voice = 0.0

    def feed(self, a: np.ndarray):
        if len(a) == 0:
            return
        rms = float(np.sqrt(np.mean(a * a)))
        # 噪声底：低于时快速下降，高于时缓慢上升
        if rms < self.noise:
            self.noise = 0.9 * self.noise + 0.1 * rms
        else:
            self.noise = 0.99 * self.noise + 0.01 * rms
        thr = max(0.008, self.noise * self.mult)
        now = time.monotonic()
        out = None
        with self.lock:
            if rms > thr:
                if not self.in_speech:
                    self.in_speech = True
                    self.buf = list(self.pre)
                    self.n = sum(len(x) for x in self.buf)
                self.last_voice = now
                self.speech_n += len(a)
            if self.in_speech:
                self.buf.append(a)
                self.n += len(a)
                if self.n >= self.max_s * SR:
                    out = self._take()
            else:
                self.pre.append(a)
        if out is not None:
            self._emit(out)

    def tick(self):
        out = None
        with self.lock:
            if self.in_speech and time.monotonic() - self.last_voice > self.silence_s:
                out = self._take()
        if out is not None:
            self._emit(out)

    def flush(self):
        with self.lock:
            out = self._take() if self.in_speech else None
        if out is not None:
            self._emit(out)

    def _take(self):
        audio = np.concatenate(self.buf) if self.buf else np.zeros(0, np.float32)
        speech_n = self.speech_n
        self._reset()
        self.pre.clear()
        return audio, speech_n

    def _emit(self, out):
        audio, speech_n = out
        if speech_n >= self.min_speech_s * SR:
            self.on_segment(self.source, audio)


class AudioEngine:
    """管理多个音源。实时模式把数据送进 Segmenter；练习模式把麦克风录成一整段。"""

    def __init__(self, cfg, on_segment, on_error):
        self.cfg = cfg
        self.on_segment = on_segment
        self.on_error = on_error
        self.sources = {}
        self.segmenters = {}
        self.live = False
        self.recording = False
        self.rec_buf = []
        self.lock = threading.Lock()
        self._ticker = None

    def _ensure(self, names):
        for name in names:
            src = self.sources.get(name)
            if src is None or not src.is_alive():
                src = AudioSource(name, self._on_chunk, self.on_error)
                self.sources[name] = src
                src.start()

    def _stop_unused(self):
        needed = set()
        if self.live:
            needed |= set(self.cfg.get("sources", ["system", "mic"]))
        if self.recording:
            needed.add("mic")
        for name in list(self.sources):
            if name not in needed:
                self.sources.pop(name).stop()

    def _on_chunk(self, source, chunk):
        with self.lock:
            if self.recording and source == "mic":
                self.rec_buf.append(chunk)
            seg = self.segmenters.get(source) if self.live else None
        if seg is not None:
            seg.feed(chunk)

    def _tick_loop(self):
        while self.live:
            for seg in list(self.segmenters.values()):
                seg.tick()
            time.sleep(0.1)

    def start_live(self):
        if self.live:
            return
        names = self.cfg.get("sources", ["system", "mic"])
        self.segmenters = {
            n: Segmenter(n, self.on_segment,
                         silence_s=self.cfg.get("silence_seconds", 0.8),
                         min_speech_s=self.cfg.get("min_speech_seconds", 0.6),
                         threshold_mult=self.cfg.get("threshold_mult", 3.0))
            for n in names
        }
        self.live = True
        self._ensure(names)
        self._ticker = threading.Thread(target=self._tick_loop, daemon=True)
        self._ticker.start()

    def stop_live(self):
        if not self.live:
            return
        self.live = False
        for seg in self.segmenters.values():
            seg.flush()
        self.segmenters = {}
        self._stop_unused()

    def start_recording(self):
        with self.lock:
            self.rec_buf = []
            self.recording = True
        self._ensure(["mic"])

    def stop_recording(self) -> np.ndarray:
        with self.lock:
            self.recording = False
            buf, self.rec_buf = self.rec_buf, []
        self._stop_unused()
        return np.concatenate(buf) if buf else np.zeros(0, np.float32)
