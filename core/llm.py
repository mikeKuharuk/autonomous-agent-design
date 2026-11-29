"""Модель Claude для всіх робіт курсу."""

MODEL_NAME = "claude-sonnet-5-5"


def make_model(model_name: str = MODEL_NAME, max_tokens: int = 4096, request_timeout_s: float = 60):
    """Без temperature/top_p: моделі 5.5 відхиляють нестандартні значення."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model_name, max_tokens=max_tokens, timeout=request_timeout_s, max_retries=2)
