"""Zero-dependency OpenAI-compatible HTTP client with concurrent execution."""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .pricing import estimate_cost

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


class LLMRequestError(RuntimeError):
    """Raised when an OpenAI-compatible API request fails."""

    def __init__(self, message: str, *, label: str = "", status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.label = label
        self.status_code = status_code


@dataclass(frozen=True)
class EndpointConfig:
    """Configuration for one model/prompt side of a comparison."""

    label: str
    model: str
    prompt: str
    system: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    timeout: float = 60.0
    stream: bool = True


@dataclass(frozen=True)
class CompletionResult:
    """Result and telemetry for a single LLM completion."""

    label: str
    model: str
    resolved_model: str
    base_url: str
    text: str
    ttft_ms: float
    latency_ms: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    cost_usd: Optional[float]
    finish_reason: Optional[str] = None
    streamed: bool = False


def resolve_endpoint(
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, Optional[str]]:
    """Resolve (effective_model, base_url, api_key) from explicit args, model prefix, and env."""
    environ = env if env is not None else os.environ
    effective_model = model.strip()
    lower = effective_model.lower()

    resolved_url = base_url.strip() if base_url else ""
    if not resolved_url:
        if lower.startswith("ollama/"):
            effective_model = effective_model.split("/", 1)[1]
            ollama_host = environ.get("OLLAMA_HOST", "").strip()
            if ollama_host:
                if not ollama_host.startswith(("http://", "https://")):
                    ollama_host = "http://" + ollama_host
                resolved_url = ollama_host.rstrip("/") + "/v1"
            else:
                resolved_url = DEFAULT_OLLAMA_BASE_URL
        elif lower.startswith("grok-"):
            resolved_url = environ.get("XAI_BASE_URL", DEFAULT_XAI_BASE_URL).strip()
        else:
            resolved_url = environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip()

    resolved_url = resolved_url.rstrip("/")

    resolved_key = api_key.strip() if api_key else ""
    if not resolved_key:
        url_lower = resolved_url.lower()
        if "x.ai" in url_lower or lower.startswith("grok-"):
            resolved_key = environ.get("XAI_API_KEY", "").strip() or environ.get("OPENAI_API_KEY", "").strip()
        elif "openrouter.ai" in url_lower:
            resolved_key = environ.get("OPENROUTER_API_KEY", "").strip() or environ.get("OPENAI_API_KEY", "").strip()
        elif _is_local_url(url_lower):
            resolved_key = environ.get("OPENAI_API_KEY", "").strip()
        else:
            resolved_key = environ.get("OPENAI_API_KEY", "").strip()

    return effective_model, resolved_url, (resolved_key or None)


def _is_local_url(url_lower: str) -> bool:
    return (
        "://localhost" in url_lower
        or "://127.0.0.1" in url_lower
        or "://[::1]" in url_lower
        or "://0.0.0.0" in url_lower
    )


def _build_chat_url(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def _extract_error_message(raw_body: bytes, fallback: str) -> str:
    text = raw_body.decode("utf-8", errors="replace").strip()
    if not text:
        return fallback
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:300]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if parsed.get("message"):
            return str(parsed["message"])
    return text[:300]


def _extract_usage(obj: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None, None, None
    p = usage.get("prompt_tokens")
    c = usage.get("completion_tokens")
    t = usage.get("total_tokens")
    p_int = int(p) if isinstance(p, (int, float)) else None
    c_int = int(c) if isinstance(c, (int, float)) else None
    t_int = int(t) if isinstance(t, (int, float)) else None
    if t_int is None and p_int is not None and c_int is not None:
        t_int = p_int + c_int
    return p_int, c_int, t_int


def _parse_json_completion(
    data: Dict[str, Any],
    *,
    config: EndpointConfig,
    effective_model: str,
    base_url: str,
    elapsed_ms: float,
) -> CompletionResult:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMRequestError(
            f"Response from {base_url} contained no choices",
            label=config.label,
        )
    first = choices[0]
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        content = first.get("text", "")
    text = str(content)
    finish_reason = first.get("finish_reason")
    resolved_model = str(data.get("model") or effective_model)
    p_tok, c_tok, t_tok = _extract_usage(data)
    cost = estimate_cost(resolved_model, p_tok, c_tok)
    if cost is None and resolved_model != effective_model:
        cost = estimate_cost(effective_model, p_tok, c_tok)

    return CompletionResult(
        label=config.label,
        model=config.model,
        resolved_model=resolved_model,
        base_url=base_url,
        text=text,
        ttft_ms=round(elapsed_ms, 2),
        latency_ms=round(elapsed_ms, 2),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        cost_usd=cost,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        streamed=False,
    )


def _send_request(
    url: str,
    payload: Dict[str, Any],
    api_key: Optional[str],
    timeout: float,
    config: EndpointConfig,
    effective_model: str,
    base_url: str,
) -> CompletionResult:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "User-Agent": "llmdiff/0.1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    start = time.perf_counter()

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if payload.get("stream") and "text/event-stream" in content_type:
                chunks: List[str] = []
                ttft_ms: Optional[float] = None
                resolved_model = effective_model
                finish_reason: Optional[str] = None
                p_tok: Optional[int] = None
                c_tok: Optional[int] = None
                t_tok: Optional[int] = None

                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if event.get("model"):
                        resolved_model = str(event["model"])
                    ep, ec, et = _extract_usage(event)
                    if ep is not None or ec is not None or et is not None:
                        p_tok, c_tok, t_tok = ep, ec, et
                    choices = event.get("choices") or []
                    if choices:
                        choice = choices[0]
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - start) * 1000.0
                            chunks.append(str(piece))

                total_ms = (time.perf_counter() - start) * 1000.0
                if ttft_ms is None:
                    ttft_ms = total_ms
                cost = estimate_cost(resolved_model, p_tok, c_tok)
                if cost is None and resolved_model != effective_model:
                    cost = estimate_cost(effective_model, p_tok, c_tok)
                return CompletionResult(
                    label=config.label,
                    model=config.model,
                    resolved_model=resolved_model,
                    base_url=base_url,
                    text="".join(chunks),
                    ttft_ms=round(ttft_ms, 2),
                    latency_ms=round(total_ms, 2),
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    cost_usd=cost,
                    finish_reason=finish_reason,
                    streamed=True,
                )

            raw_bytes = resp.read()
            total_ms = (time.perf_counter() - start) * 1000.0
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise LLMRequestError(
                    f"Invalid JSON response from {url}: {exc}",
                    label=config.label,
                ) from exc
            return _parse_json_completion(
                parsed,
                config=config,
                effective_model=effective_model,
                base_url=base_url,
                elapsed_ms=total_ms,
            )

    except urllib.error.HTTPError as exc:
        err_body = exc.read() if exc.fp is not None else b""
        detail = _extract_error_message(err_body, str(exc.reason))
        raise LLMRequestError(
            f"HTTP {exc.code} from {url} ({config.label}): {detail}",
            label=config.label,
            status_code=exc.code,
        ) from exc
    except urllib.error.URLError as exc:
        raise LLMRequestError(
            f"Network error calling {url} ({config.label}): {exc.reason}",
            label=config.label,
        ) from exc
    except TimeoutError as exc:
        raise LLMRequestError(
            f"Timed out after {timeout}s calling {url} ({config.label})",
            label=config.label,
        ) from exc


def call_completion(config: EndpointConfig) -> CompletionResult:
    """Execute a single chat completion request against an OpenAI-compatible endpoint."""
    effective_model, base_url, api_key = resolve_endpoint(
        config.model,
        base_url=config.base_url,
        api_key=config.api_key,
    )
    if not api_key and not _is_local_url(base_url.lower()):
        raise LLMRequestError(
            f"Missing API key for {config.label} ({base_url}). "
            "Set OPENAI_API_KEY / XAI_API_KEY / OPENROUTER_API_KEY or pass --api-key-a / --api-key-b.",
            label=config.label,
        )

    messages: List[Dict[str, str]] = []
    if config.system:
        messages.append({"role": "system", "content": config.system})
    messages.append({"role": "user", "content": config.prompt})

    payload: Dict[str, Any] = {
        "model": effective_model,
        "messages": messages,
        "temperature": config.temperature,
    }
    if config.max_tokens is not None:
        payload["max_tokens"] = config.max_tokens
    if config.stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

    url = _build_chat_url(base_url)
    try:
        return _send_request(url, payload, api_key, config.timeout, config, effective_model, base_url)
    except LLMRequestError as exc:
        # Some OpenAI-compatible servers reject stream_options on streaming requests
        if config.stream and exc.status_code == 400 and "stream_options" in str(exc).lower():
            fallback_payload = dict(payload)
            fallback_payload.pop("stream_options", None)
            return _send_request(
                url, fallback_payload, api_key, config.timeout, config, effective_model, base_url
            )
        raise


def run_pair(config_a: EndpointConfig, config_b: EndpointConfig) -> Tuple[CompletionResult, CompletionResult]:
    """Call both endpoints concurrently and return (result_a, result_b)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(call_completion, config_a)
        future_b = pool.submit(call_completion, config_b)
        result_a = future_a.result()
        result_b = future_b.result()
    return result_a, result_b
