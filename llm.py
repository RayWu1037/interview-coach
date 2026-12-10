"""OpenAI 兼容接口：OpenAI / Ollama / Claude（OpenAI 兼容端点）/ DeepSeek 等都能用。"""
import os

from openai import AsyncOpenAI

OPEN, CLOSE = "<think>", "</think>"


def _partial_tag(buf: str, tag: str) -> int:
    """buf 末尾有多少字符可能是 tag 的开头（流式切块时标签会被切断）。"""
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


class LLM:
    def __init__(self, cfg):
        self.cfg = cfg
        key = os.environ.get(cfg.get("api_key_env") or "", "") or cfg.get("api_key") or "none"
        self.client = AsyncOpenAI(base_url=cfg.get("base_url"), api_key=key)
        self.model = cfg.get("model")
        # 原样透传给接口的额外参数，例如 Ollama 的 reasoning_effort: none（关掉 Qwen3 思考，出字更快）
        self.extra_body = cfg.get("extra_body") or None

    async def _raw(self, messages, temperature):
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.cfg.get("temperature", 0.4) if temperature is None else temperature,
            stream=True,
            extra_body=self.extra_body,
        )
        async for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def stream(self, messages, temperature=None):
        """流式输出正文；推理模型写进正文的 <think>...</think> 会被过滤掉。"""
        buf, in_think, started = "", False, False
        async for piece in self._raw(messages, temperature):
            buf += piece
            while True:
                if in_think:
                    i = buf.find(CLOSE)
                    if i < 0:
                        buf = buf[len(buf) - _partial_tag(buf, CLOSE):]
                        break
                    buf, in_think = buf[i + len(CLOSE):], False
                    continue
                i = buf.find(OPEN)
                if i >= 0:
                    out, buf, in_think = buf[:i], buf[i + len(OPEN):], True
                else:
                    keep = _partial_tag(buf, OPEN)
                    out, buf = buf[:len(buf) - keep], buf[len(buf) - keep:]
                if not started:
                    out = out.lstrip()
                if out:
                    started = True
                    yield out
                if not in_think:
                    break
        if buf and not in_think:
            yield buf if started else buf.lstrip()

    async def complete(self, messages, temperature=None) -> str:
        return "".join([t async for t in self.stream(messages, temperature)])
