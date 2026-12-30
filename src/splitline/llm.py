"""Tiny OpenAI-compatible chat client.

Works with NVIDIA NIM (``https://integrate.api.nvidia.com/v1``), Vercel AI
Gateway (``https://ai-gateway.vercel.sh/v1``) and local Ollama
(``http://localhost:11434/v1``). Only the standard library and httpx are used,
so there is no provider SDK to keep in step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from . import __version__
from .config import LLMConfig

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_RETRY_AFTER_SECONDS = 20.0


class LLMError(RuntimeError):
    """The endpoint could not be reached or did not return a usable message."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass
class LLMResponse:
    content: str
    model: str = ""
    finish_reason: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw = (response.headers.get("retry-after") or "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _extract_content(payload: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("LLM response had no choices", retryable=True)
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message.get("content")
    if isinstance(content, list):
        # Some gateways return content parts instead of a plain string.
        content = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM response had empty message content", retryable=True)
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    return content.strip(), str(choice.get("finish_reason") or ""), usage


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._transport = transport
        self._sleep = sleep

    def _payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        config = self.config
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_output_tokens,
            "stream": False,
        }
        # Provider-specific switches (e.g. reasoning_effort) stay opt-in.
        for key, value in config.extra_body.items():
            payload.setdefault(key, value)
        return payload

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        config = self.config
        if not config.api_key:
            raise LLMError("No LLM API key configured")
        if not config.base_url:
            raise LLMError("No LLM base URL configured")

        url = f"{config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"Splitline/{__version__}",
        }
        payload = self._payload(system_prompt, user_prompt)
        last_error = "unknown error"

        for attempt in range(1, config.max_attempts + 1):
            wait = min(2.0 * (2 ** (attempt - 1)), 8.0)
            try:
                with httpx.Client(
                    timeout=config.timeout_seconds,
                    transport=self._transport,
                    follow_redirects=False,
                ) as client:
                    response = client.post(url, headers=headers, json=payload)
            except httpx.TimeoutException:
                last_error = f"timed out after {config.timeout_seconds:.0f}s"
            except httpx.HTTPError as exc:
                last_error = f"network error ({type(exc).__name__})"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        last_error = "endpoint returned a non-JSON body"
                    else:
                        try:
                            content, finish_reason, usage = _extract_content(data)
                        except LLMError as exc:
                            last_error = str(exc)
                        else:
                            return LLMResponse(
                                content=content,
                                model=str(data.get("model") or config.model),
                                finish_reason=finish_reason,
                                usage=usage,
                                attempts=attempt,
                            )
                elif status in RETRYABLE_STATUS:
                    detail = response.text[:160].strip().replace("\n", " ")
                    last_error = f"HTTP {status}" + (f" ({detail})" if detail else "")
                    retry_after = _retry_after_seconds(response)
                    if retry_after is not None:
                        wait = max(wait, retry_after)
                else:
                    detail = response.text[:200].strip().replace("\n", " ")
                    raise LLMError(
                        f"LLM endpoint returned HTTP {status}" + (f": {detail}" if detail else ""),
                        status=status,
                    )
            if attempt < config.max_attempts:
                self._sleep(wait)

        raise LLMError(
            f"LLM request failed after {config.max_attempts} attempt(s): {last_error}",
            retryable=True,
        )
