"""Stateless LLM provider wrappers with retry/backoff, sync+async support, and cost tracking."""

from __future__ import annotations

import asyncio
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import quote, urlparse

import httpx

from liquidbench.schema import TaskSpec

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})
_OFFICIAL_OPENAI_ORIGIN = ("https", "api.openai.com", 443)
_OFFICIAL_ANTHROPIC_ORIGIN = ("https", "api.anthropic.com", 443)
_OFFICIAL_GEMINI_ORIGIN = ("https", "generativelanguage.googleapis.com", 443)
_SAFE_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _origin_tuple(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else 0)
    return (scheme, host, port)


def _validate_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"Invalid base_url (missing host): {url!r}")
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in _LOOPBACK_HOSTS:
        return cleaned
    raise ValueError(
        f"Refusing insecure base_url {url!r}: require https:// for non-loopback hosts "
        f"(http:// is only allowed for {', '.join(sorted(_LOOPBACK_HOSTS))})."
    )


def _validate_gemini_model(model: str) -> str:
    if not model or ".." in model or not _SAFE_GEMINI_MODEL_RE.fullmatch(model):
        raise ValueError(
            f"Invalid Gemini model identifier {model!r}: must match [A-Za-z0-9][A-Za-z0-9._-]* "
            "without '/', '?', '#', ':', or '..'."
        )
    return model

# Approximate USD per 1M tokens (input, output) for cost tracking estimates only.
# Rates are approximate estimates and may differ from live provider billing;
# unknown/local models default to 0.0.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "claude-opus-5": (15.00, 75.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-5": (1.00, 5.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a completion using prefix-matched public token rates."""
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return 0.0
    lower = model.lower()
    # Match longest prefix first so e.g. gpt-4o-mini wins over gpt-4o.
    for prefix in sorted(MODEL_PRICING_PER_1M, key=len, reverse=True):
        if lower.startswith(prefix):
            in_rate, out_rate = MODEL_PRICING_PER_1M[prefix]
            return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 8)
    return 0.0


def _retry_delay_sec(response: Optional[httpx.Response], attempt: int, base_delay: float) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(0.0, min(float(retry_after), 60.0))
            except ValueError:
                pass
    return min(base_delay * (2**attempt), 60.0)


def _post_json_sync(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: float = 120.0,
    max_retries: int = 4,
    base_delay: float = 0.5,
) -> tuple[dict[str, Any], float]:
    """Send a stateless POST JSON request with exponential backoff retries."""
    t0 = time.perf_counter()
    last_error: Optional[Exception] = None
    with httpx.Client(timeout=timeout_sec) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = client.post(url, headers=headers, json=payload)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt >= max_retries:
                    raise
                time.sleep(_retry_delay_sec(None, attempt, base_delay))
                continue
            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                time.sleep(_retry_delay_sec(resp, attempt, base_delay))
                continue
            resp.raise_for_status()
            return resp.json(), time.perf_counter() - t0
    assert last_error is not None
    raise last_error


async def _post_json_async(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: float = 120.0,
    max_retries: int = 4,
    base_delay: float = 0.5,
) -> tuple[dict[str, Any], float]:
    """Async counterpart to _post_json_sync with exponential backoff retries."""
    t0 = time.perf_counter()
    last_error: Optional[Exception] = None
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = await client.post(url, headers=headers, json=payload)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt >= max_retries:
                    raise
                await asyncio.sleep(_retry_delay_sec(None, attempt, base_delay))
                continue
            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                await asyncio.sleep(_retry_delay_sec(resp, attempt, base_delay))
                continue
            resp.raise_for_status()
            return resp.json(), time.perf_counter() - t0
    assert last_error is not None
    raise last_error


@dataclass
class ProviderResponse:
    """Normalized LLM provider completion with token, latency, and cost accounting."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0
    cost_usd: float = 0.0
    stop_reason: Optional[str] = None
    content_block_types: list[str] = field(default_factory=list)
    raw_payload: dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):
    """Abstract stateless LLM provider interface."""

    def __init__(
        self,
        model: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_retries: int = 4,
        base_delay: float = 0.5,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.base_delay = base_delay

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        """Generate a completion synchronously."""

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        """Generate a completion asynchronously."""
        return await asyncio.to_thread(
            self.generate,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )


class OpenAIProvider(BaseProvider):
    """OpenAI Chat Completions provider (also supports any OpenAI-compatible endpoint)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        compat: bool = False,
        timeout_sec: float = 120.0,
        max_retries: int = 4,
        base_delay: float = 0.5,
    ) -> None:
        resolved_url = _validate_base_url(base_url or "https://api.openai.com/v1")
        if api_key is not None:
            resolved_key = api_key
        elif compat:
            resolved_key = os.environ.get("OPENAI_COMPAT_API_KEY")
        elif _origin_tuple(resolved_url) == _OFFICIAL_OPENAI_ORIGIN:
            resolved_key = os.environ.get("OPENAI_API_KEY")
        else:
            resolved_key = None
        super().__init__(
            model,
            api_key=resolved_key,
            base_url=resolved_url,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            base_delay=base_delay,
        )

    def _request_args(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        return url, headers, payload

    def _parse_response(self, data: dict[str, Any], latency_sec: float) -> ProviderResponse:
        choices = data.get("choices") or []
        text = ""
        stop_reason: Optional[str] = None
        content_block_types: list[str] = []
        if choices:
            first = choices[0] or {}
            raw_reason = first.get("finish_reason")
            stop_reason = str(raw_reason) if raw_reason is not None else None
            message = first.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                text = content
                if content:
                    content_block_types.append("text")
            elif isinstance(content, list):
                text_parts: list[str] = []
                for part in content:
                    if isinstance(part, dict):
                        ptype = str(part.get("type", "unknown"))
                        content_block_types.append(ptype)
                        if ptype == "text" and isinstance(part.get("text"), str):
                            text_parts.append(part["text"])
                    elif isinstance(part, str):
                        content_block_types.append("text")
                        text_parts.append(part)
                text = "".join(text_parts)
            elif content is not None:
                text = str(content)
                if text:
                    content_block_types.append("text")
            if message.get("refusal"):
                content_block_types.append("refusal")
            if message.get("tool_calls"):
                content_block_types.append("tool_call")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        return ProviderResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=round(latency_sec, 6),
            cost_usd=estimate_cost_usd(self.model, prompt_tokens, completion_tokens),
            stop_reason=stop_reason,
            content_block_types=content_block_types,
            raw_payload=data,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url, headers, payload = self._request_args(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        data, latency = _post_json_sync(
            url,
            headers=headers,
            payload=payload,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
        )
        return self._parse_response(data, latency)

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url, headers, payload = self._request_args(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        data, latency = await _post_json_async(
            url,
            headers=headers,
            payload=payload,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
        )
        return self._parse_response(data, latency)


class AnthropicProvider(BaseProvider):
    """Anthropic Messages REST API provider."""

    def __init__(
        self,
        model: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: float = 300.0,
        max_retries: int = 4,
        base_delay: float = 0.5,
    ) -> None:
        resolved_url = _validate_base_url(base_url or "https://api.anthropic.com")
        if api_key is not None:
            resolved_key = api_key
        elif _origin_tuple(resolved_url) == _OFFICIAL_ANTHROPIC_ORIGIN:
            resolved_key = os.environ.get("ANTHROPIC_API_KEY")
        else:
            resolved_key = None
        super().__init__(
            model,
            api_key=resolved_key,
            base_url=resolved_url,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            base_delay=base_delay,
        )

    def _request_args(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []
        for msg in messages:
            if msg.get("role") == "system":
                system_parts.append(msg.get("content", ""))
            else:
                chat_messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "max_tokens": max_tokens,
        }
        # Claude 5+ models deprecate the `temperature` parameter.
        lower_model = self.model.lower()
        if "-5" not in lower_model and not lower_model.startswith("claude-5"):
            payload["temperature"] = temperature
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        return url, headers, payload

    def _parse_response(self, data: dict[str, Any], latency_sec: float) -> ProviderResponse:
        blocks = data.get("content") or []
        content_block_types = [
            str(block.get("type", "unknown"))
            for block in blocks
            if isinstance(block, dict)
        ]
        text = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        raw_reason = data.get("stop_reason")
        stop_reason = str(raw_reason) if raw_reason is not None else None
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        return ProviderResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=round(latency_sec, 6),
            cost_usd=estimate_cost_usd(self.model, prompt_tokens, completion_tokens),
            stop_reason=stop_reason,
            content_block_types=content_block_types,
            raw_payload=data,
        )

    @staticmethod
    def _is_transient_empty(resp: ProviderResponse) -> bool:
        if resp.text != "" or resp.completion_tokens != 0:
            return False
        reason = (resp.stop_reason or "").lower()
        if "refusal" in reason or "content_filter" in reason or "safety" in reason:
            return False
        return True

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url, headers, payload = self._request_args(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        data, latency = _post_json_sync(
            url,
            headers=headers,
            payload=payload,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
        )
        parsed = self._parse_response(data, latency)
        if self._is_transient_empty(parsed):
            time.sleep(min(self.base_delay, 2.0))
            data2, latency2 = _post_json_sync(
                url,
                headers=headers,
                payload=payload,
                timeout_sec=self.timeout_sec,
                max_retries=self.max_retries,
                base_delay=self.base_delay,
            )
            parsed = self._parse_response(data2, latency + latency2)
        return parsed

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url, headers, payload = self._request_args(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        data, latency = await _post_json_async(
            url,
            headers=headers,
            payload=payload,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
        )
        parsed = self._parse_response(data, latency)
        if self._is_transient_empty(parsed):
            await asyncio.sleep(min(self.base_delay, 2.0))
            data2, latency2 = await _post_json_async(
                url,
                headers=headers,
                payload=payload,
                timeout_sec=self.timeout_sec,
                max_retries=self.max_retries,
                base_delay=self.base_delay,
            )
            parsed = self._parse_response(data2, latency + latency2)
        return parsed


class GeminiProvider(BaseProvider):
    """Google Gemini generateContent REST API provider."""

    def __init__(
        self,
        model: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_retries: int = 4,
        base_delay: float = 0.5,
    ) -> None:
        validated_model = _validate_gemini_model(model)
        resolved_url = _validate_base_url(base_url or "https://generativelanguage.googleapis.com")
        if api_key is not None:
            resolved_key = api_key
        elif _origin_tuple(resolved_url) == _OFFICIAL_GEMINI_ORIGIN:
            resolved_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        else:
            resolved_key = None
        super().__init__(
            validated_model,
            api_key=resolved_key,
            base_url=resolved_url,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            base_delay=base_delay,
        )

    def _request_args(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        safe_model = quote(_validate_gemini_model(self.model), safe="")
        url = f"{self.base_url}/v1beta/models/{safe_model}:generateContent"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            text = msg.get("content", "")
            if role == "system":
                system_parts.append(text)
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return url, headers, payload

    def _parse_response(self, data: dict[str, Any], latency_sec: float) -> ProviderResponse:
        candidates = data.get("candidates") or []
        text = ""
        stop_reason: Optional[str] = None
        content_block_types: list[str] = []
        if candidates:
            first = candidates[0] or {}
            raw_reason = first.get("finishReason")
            stop_reason = str(raw_reason) if raw_reason is not None else None
            content = first.get("content") or {}
            parts = content.get("parts") or []
            text_parts: list[str] = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if p.get("thought"):
                    content_block_types.append("thought")
                elif "text" in p:
                    content_block_types.append("text")
                    if isinstance(p.get("text"), str):
                        text_parts.append(p["text"])
                elif "functionCall" in p:
                    content_block_types.append("functionCall")
                else:
                    content_block_types.append(next(iter(p.keys()), "unknown"))
            text = "".join(text_parts)
        else:
            prompt_feedback = data.get("promptFeedback") or {}
            raw_reason = prompt_feedback.get("blockReason")
            stop_reason = str(raw_reason) if raw_reason is not None else None
        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        return ProviderResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=round(latency_sec, 6),
            cost_usd=estimate_cost_usd(self.model, prompt_tokens, completion_tokens),
            stop_reason=stop_reason,
            content_block_types=content_block_types,
            raw_payload=data,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url, headers, payload = self._request_args(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        data, latency = _post_json_sync(
            url,
            headers=headers,
            payload=payload,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
        )
        return self._parse_response(data, latency)

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        url, headers, payload = self._request_args(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        data, latency = await _post_json_async(
            url,
            headers=headers,
            payload=payload,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
        )
        return self._parse_response(data, latency)


class MockReferenceProvider(BaseProvider):
    """Deterministic offline provider returning reference solutions or a configured response map."""

    def __init__(
        self,
        model: str = "mock-reference",
        *,
        responses: Optional[dict[str, str]] = None,
        tasks: Optional[Sequence[TaskSpec]] = None,
        default_response: str = "",
        response_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
    ) -> None:
        super().__init__(model)
        self.responses: dict[str, str] = dict(responses or {})
        self.default_response = default_response
        self.response_fn = response_fn
        if tasks:
            self.register_tasks(tasks)

    def register_tasks(self, tasks: Sequence[TaskSpec]) -> None:
        """Index task prompts and IDs to their reference solutions before execution."""
        for task in tasks:
            if task.reference_solution is not None:
                self.responses.setdefault(task.prompt, task.reference_solution)
                self.responses.setdefault(task.task_id, task.reference_solution)

    def _resolve_text(self, messages: list[dict[str, str]]) -> str:
        if self.response_fn is not None:
            return self.response_fn(messages)
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if content in self.responses:
                    return self.responses[content]
        return self.default_response

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        text = self._resolve_text(messages)
        prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
        completion_tokens = len(text.split())
        return ProviderResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=0.0,
            cost_usd=0.0,
            raw_payload={"mock": True, "temperature": temperature, "max_tokens": max_tokens},
        )


def create_provider(
    provider_name: str,
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> BaseProvider:
    """Instantiate an LLM provider wrapper by canonical name."""
    name = provider_name.strip().lower()
    if name == "openai":
        return OpenAIProvider(model=model, api_key=api_key, base_url=base_url)
    if name == "openai-compat":
        return OpenAIProvider(model=model, api_key=api_key, base_url=base_url, compat=True)
    if name == "anthropic":
        return AnthropicProvider(model=model, api_key=api_key, base_url=base_url)
    if name == "gemini":
        return GeminiProvider(model=model, api_key=api_key, base_url=base_url)
    if name == "mock-reference":
        return MockReferenceProvider(model=model)
    raise ValueError(
        f"Unsupported provider '{provider_name}'. "
        "Expected one of: openai, openai-compat, anthropic, gemini, mock-reference."
    )
