"""OpenAI-compatible clients configured exclusively through environment variables."""
from __future__ import annotations

import os


_SYNC_CLIENT = None


_ASYNC_CLIENT = None


def _openai_client(async_client: bool):
    global _SYNC_CLIENT, _ASYNC_CLIENT
    if async_client and _ASYNC_CLIENT is not None:
        return _ASYNC_CLIENT
    if not async_client and _SYNC_CLIENT is not None:
        return _SYNC_CLIENT
    try:
        from openai import AsyncOpenAI, OpenAI
    except Exception as exc:
        raise RuntimeError("openai package is required for live generation") from exc
    kwargs = {"api_key": os.getenv("OPENAI_API_KEY", "")}
    base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    if async_client:
        _ASYNC_CLIENT = AsyncOpenAI(**kwargs)
        return _ASYNC_CLIENT
    _SYNC_CLIENT = OpenAI(**kwargs)
    return _SYNC_CLIENT


def _llm_invoke(messages: list[dict[str, str]], model_type: str) -> str:
    response = _openai_client(False).chat.completions.create(
        model=model_type,
        messages=messages,
        temperature=0,
        max_tokens=1024,
    )
    return response.choices[0].message.content or ""


async def _allm_invoke(messages: list[dict[str, str]], model_type: str) -> str:
    response = await _openai_client(True).chat.completions.create(
        model=model_type,
        messages=messages,
        temperature=0,
        max_tokens=1024,
    )
    return response.choices[0].message.content or ""
