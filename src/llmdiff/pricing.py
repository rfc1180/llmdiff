"""Model pricing table (USD per 1M tokens) and cost estimation helpers."""

from __future__ import annotations

from typing import Optional, Tuple

# (input_usd_per_1m, output_usd_per_1m)
# Approximate list prices for common models; returns None for unknown/local models.
MODEL_PRICING: dict[str, Tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "o1": (15.00, 60.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    # xAI
    "grok-3": (3.00, 15.00),
    "grok-3-mini": (0.30, 0.50),
    "grok-3-fast": (5.00, 25.00),
    "grok-3-mini-fast": (0.60, 4.00),
    "grok-2": (2.00, 10.00),
    # Anthropic (via OpenRouter / OpenAI-compatible gateways)
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    # Google (via OpenAI-compatible endpoints)
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    # Meta / Mistral hosted defaults
    "llama-3.3-70b-instruct": (0.60, 0.60),
    "mistral-large": (2.00, 6.00),
}


def lookup_pricing(model: str) -> Optional[Tuple[float, float]]:
    """Return (input_per_1m, output_per_1m) for a model name, or None if unknown."""
    normalized = model.strip().lower()
    if not normalized:
        return None

    # Strip provider prefixes like "openai/gpt-4o-mini" or "x-ai/grok-3-mini"
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]

    if normalized in MODEL_PRICING:
        return MODEL_PRICING[normalized]

    # Longest prefix match (handles dated snapshots like gpt-4o-mini-2024-07-18)
    best_match: Optional[str] = None
    for key in MODEL_PRICING:
        if normalized.startswith(key + "-") or normalized.startswith(key + ":"):
            if best_match is None or len(key) > len(best_match):
                best_match = key
    if best_match is not None:
        return MODEL_PRICING[best_match]
    return None


def estimate_cost(
    model: str,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
) -> Optional[float]:
    """Estimate total USD cost for a completion, or None if unknown."""
    if prompt_tokens is None and completion_tokens is None:
        return None
    rates = lookup_pricing(model)
    if rates is None:
        return None
    in_rate, out_rate = rates
    p_tok = prompt_tokens or 0
    c_tok = completion_tokens or 0
    return (p_tok * in_rate + c_tok * out_rate) / 1_000_000.0


def format_cost(cost_usd: Optional[float]) -> str:
    """Format a USD cost compactly."""
    if cost_usd is None:
        return "n/a"
    if cost_usd == 0:
        return "$0.0000"
    if cost_usd < 0.0001:
        return f"${cost_usd:.6f}"
    return f"${cost_usd:.4f}"
