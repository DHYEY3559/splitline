from __future__ import annotations

import json

import httpx
import pytest

from splitline.config import LLMConfig
from splitline.llm import LLMClient, LLMError


def make_config(**overrides) -> LLMConfig:
    values = dict(
        api_key="test-key",
        base_url="https://llm.example.test/v1",
        model="test/model",
        max_attempts=3,
        timeout_seconds=5.0,
        extra_body={"reasoning_effort": "low"},
        enabled=True,
    )
    values.update(overrides)
    return LLMConfig(**values)


def ok_body(content: str = '{"headline": "ok"}', model: str = "test/model-v2") -> dict:
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_complete_sends_openai_compatible_request():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=ok_body())

    client = LLMClient(make_config(), transport=httpx.MockTransport(handler), sleep=lambda _: None)
    response = client.complete("system prompt", "user prompt")

    assert response.content == '{"headline": "ok"}'
    assert response.model == "test/model-v2"
    assert response.attempts == 1
    assert response.usage["total_tokens"] == 15

    request = captured[0]
    assert str(request.url) == "https://llm.example.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    payload = json.loads(request.content)
    assert payload["model"] == "test/model"
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert payload["stream"] is False
    assert payload["reasoning_effort"] == "low"
    assert payload["max_tokens"] == 3000


def test_complete_retries_rate_limit_and_5xx_honouring_retry_after():
    responses = [
        httpx.Response(429, text="slow down", headers={"Retry-After": "2"}),
        httpx.Response(503, text="unavailable"),
        httpx.Response(200, json=ok_body()),
    ]
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return responses[calls["n"] - 1]

    client = LLMClient(make_config(), transport=httpx.MockTransport(handler), sleep=sleeps.append)
    response = client.complete("s", "u")

    assert calls["n"] == 3
    assert response.attempts == 3
    assert sleeps == [2.0, 4.0]


def test_retry_after_is_capped():
    responses = [
        httpx.Response(429, text="later", headers={"Retry-After": "120"}),
        httpx.Response(200, json=ok_body()),
    ]
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return responses[calls["n"] - 1]

    client = LLMClient(make_config(), transport=httpx.MockTransport(handler), sleep=sleeps.append)
    client.complete("s", "u")
    assert sleeps == [20.0]


def test_non_retryable_status_fails_immediately():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="invalid api key")

    client = LLMClient(make_config(), transport=httpx.MockTransport(handler), sleep=sleeps.append)
    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert info.value.status == 401
    assert info.value.retryable is False
    assert calls["n"] == 1
    assert sleeps == []


def test_timeouts_are_retried_then_fail():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("too slow", request=request)

    client = LLMClient(make_config(max_attempts=2), transport=httpx.MockTransport(handler), sleep=sleeps.append)
    with pytest.raises(LLMError, match="after 2 attempt"):
        client.complete("s", "u")
    assert calls["n"] == 2
    assert sleeps == [2.0]


def test_empty_choices_are_retried_and_then_reported():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"choices": []})

    client = LLMClient(make_config(max_attempts=2), transport=httpx.MockTransport(handler), sleep=lambda _: None)
    with pytest.raises(LLMError, match="no choices"):
        client.complete("s", "u")
    assert calls["n"] == 2


def test_content_parts_are_joined():
    body = ok_body()
    body["choices"][0]["message"]["content"] = [{"type": "text", "text": '{"a": '}, {"type": "text", "text": "1}"}]
    client = LLMClient(
        make_config(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)),
        sleep=lambda _: None,
    )
    assert client.complete("s", "u").content == '{"a": 1}'


def test_missing_key_is_rejected_without_a_request():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not be called
        raise AssertionError("no request expected")

    client = LLMClient(make_config(api_key=""), transport=httpx.MockTransport(handler), sleep=lambda _: None)
    with pytest.raises(LLMError, match="No LLM API key"):
        client.complete("s", "u")
