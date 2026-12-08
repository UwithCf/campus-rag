"""OpenAI 兼容的大模型客户端（零第三方依赖）。"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import __version__

DEFAULT_TIMEOUT = 60.0
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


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
    max_retries: int = 2
    retry_backoff: float = 0.5
    retry_max_delay: float = 10.0
    user_agent: str = f"campus-rag/{__version__}"

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries 不能小于 0")
        if self.retry_backoff < 0:
            raise ValueError("retry_backoff 不能小于 0")
        if self.retry_max_delay < 0:
            raise ValueError("retry_max_delay 不能小于 0")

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


class _RetryableError(Exception):
    """内部信号：这次失败可以重试。"""

    def __init__(self, error: LLMError, retry_after: float | None = None) -> None:
        super().__init__(str(error))
        self.error = error
        self.retry_after = retry_after


def _parse_retry_after(value: str | None) -> float | None:
    """只解析秒数形式的 Retry-After；HTTP 日期形式交给指数退避。"""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return max(0.0, seconds)


class LLMClient:
    """最小可用的 Chat Completions 客户端，带有限次数的指数退避重试。"""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def chat(self, messages: list[dict[str, str]]) -> str:
        """发送对话消息，返回模型文本。

        429、5xx 和网络错误会重试；4xx（除 408/429）直接失败，避免把
        Key 错误或参数错误也重试一遍。重试次数和退避时间由 LLMConfig 控制。
        """
        last_error: LLMError | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return self._chat_once(messages)
            except _RetryableError as exc:
                last_error = exc.error
                if attempt >= self.config.max_retries:
                    break
                delay = self.config.retry_backoff * (2**attempt)
                if exc.retry_after is not None:
                    delay = max(delay, exc.retry_after)
                # 单次退避有上限，否则服务端给出很长的 Retry-After 时，
                # 一次请求会把 Web 端拖到分钟级，浏览器早就断开了。
                time.sleep(min(delay, self.config.retry_max_delay))

        if last_error is None:
            raise LLMError("大模型调用失败")
        raise last_error

    def _chat_once(self, messages: list[dict[str, str]]) -> str:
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
                "User-Agent": self.config.user_agent,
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
            error = LLMError(f"大模型接口返回 {exc.code}：{detail[:300]}")
            if exc.code in RETRYABLE_STATUS:
                retry_after = _parse_retry_after(exc.headers.get("Retry-After"))
                raise _RetryableError(error, retry_after) from exc
            raise error from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise _RetryableError(
                LLMError(f"无法连接大模型接口：{reason}")
            ) from exc

        try:
            data = json.loads(body)
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMError(f"无法解析大模型返回：{body[:300]}") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("大模型返回了空回答")
        return content.strip()
