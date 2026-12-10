"""OpenAI 兼容接口：OpenAI / Ollama / Claude（OpenAI 兼容端点）/ DeepSeek 等都能用。"""
import os

from openai import AsyncOpenAI


class LLM:
    def __init__(self, cfg):
        self.cfg = cfg
        key = os.environ.get(cfg.get("api_key_env") or "", "") or cfg.get("api_key") or "none"
        self.client = AsyncOpenAI(base_url=cfg.get("base_url"), api_key=key)
        self.model = cfg.get("model")

    async def stream(self, messages, temperature=None):
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.cfg.get("temperature", 0.4) if temperature is None else temperature,
            stream=True,
        )
        async for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def complete(self, messages, temperature=None) -> str:
        return "".join([t async for t in self.stream(messages, temperature)])
