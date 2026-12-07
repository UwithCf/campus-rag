"""OpenAI 兼容的大模型客户端（零第三方依赖）。"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_TIMEOUT = 60.0


class LLMError(RuntimeError):
    """调用大模型失败。"""


@dataclass(frozen=True)
class LLMConfig:
    """大模型接口配置。兼容 OpenAI Chat Completions 协议的服务都可以使用。"""

    api_key: str
    base_url: str
    model: str
    temperature: float = 0.2
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        """从环境变量读取配置；缺任意一项则返回 None。"""
        api_key = os.environ.get("CAMPUS_RAG_API_KEY", "").strip()
        base_url = os.environ.get("CAMPUS_RAG_BASE_URL", "").strip()
        model = os.environ.get("CAMPUS_RAG_MODEL", "").strip()
        if not (api_key and base_url and model):
            return None
        return cls(api_key=api_key, base_url=base_url, model=model)

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


class LLMClient:
    """最小可用的 Chat Completions 客户端。"""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def chat(self, messages: list[dict[str, str]]) -> str:
        """发送对话消息，返回模型文本。"""
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
        }
        request = urllib.request.Request(
            self.config.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request, timeout=self.config.timeout
            ) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"大模型接口返回 {exc.code}：{detail[:300]}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"无法连接大模型接口：{exc.reason}") from exc

        try:
            data = json.loads(body)
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise LLMError(f"无法解析大模型返回：{body[:300]}") from exc
