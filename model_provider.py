"""Explicit model-provider selection with a free-only OpenRouter path."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from agent_loop import (
    DEFAULT_MODEL, DEFAULT_REQUEST_TIMEOUT_SECONDS, MAX_OUTPUT_TOKENS, AgentLoopError,
)


DEFAULT_PROVIDER = "openrouter"
OPENROUTER_BASE_URL = "https://openrouter.ai/api"
OPENROUTER_FREE_MODEL = "openrouter/free"
OPENROUTER_MAX_OUTPUT_TOKENS = 4096


class ProviderConfigError(ValueError):
    """The selected provider is missing credentials or violates the free-only rule."""


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    model: str
    api_key: str = field(repr=False)

    @property
    def max_output_tokens(self) -> int:
        return OPENROUTER_MAX_OUTPUT_TOKENS if self.name == "openrouter" else MAX_OUTPUT_TOKENS


def _is_free_openrouter_model(model: str) -> bool:
    return model == OPENROUTER_FREE_MODEL or model.endswith(":free")


def resolve_provider(
    provider: str | None = None,
    model: str | None = None,
    *,
    environment: Mapping[str, str] | None = None,
) -> ProviderConfig:
    """Choose one provider without silently falling back to a paid one."""
    env = os.environ if environment is None else environment
    name = (provider or env.get("AI_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if name == "openrouter":
        selected_model = (model or env.get("OPENROUTER_MODEL") or OPENROUTER_FREE_MODEL).strip()
        if not _is_free_openrouter_model(selected_model):
            raise ProviderConfigError(
                "OpenRouter model must be openrouter/free or end in :free"
            )
        api_key = env.get("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key == "your_openrouter_key_here":
            raise ProviderConfigError("Set OPENROUTER_API_KEY in private app secrets")
        return ProviderConfig(name=name, model=selected_model, api_key=api_key)
    if name == "anthropic":
        selected_model = (model or env.get("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()
        if not selected_model:
            raise ProviderConfigError("Anthropic model must be nonempty")
        api_key = env.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key or api_key == "your_api_key_here":
            raise ProviderConfigError("Set ANTHROPIC_API_KEY in private app secrets")
        return ProviderConfig(name=name, model=selected_model, api_key=api_key)
    raise ProviderConfigError("AI_PROVIDER must be openrouter or anthropic")


def validate_judge_model(config: ProviderConfig, model: str | None) -> str:
    """Keep live evaluations on free models unless Anthropic was explicitly selected."""
    selected = (model or config.model).strip()
    if config.name == "openrouter" and not _is_free_openrouter_model(selected):
        raise ProviderConfigError(
            "OpenRouter judge model must be openrouter/free or end in :free"
        )
    if not selected:
        raise ProviderConfigError("Judge model must be nonempty")
    return selected


def create_provider_client(
    config: ProviderConfig,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> Any:
    """Use the Anthropic-format Messages API with provider-specific credentials."""
    if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 600:
        raise ValueError("timeout_seconds must be between 1 and 600")
    try:
        from anthropic import Anthropic
    except ImportError as exc:
        raise AgentLoopError("The anthropic package is missing") from exc
    if config.name == "openrouter":
        if not _is_free_openrouter_model(config.model):
            raise ProviderConfigError("OpenRouter model must be free")
        return Anthropic(
            auth_token=config.api_key,
            base_url=OPENROUTER_BASE_URL,
            timeout=timeout_seconds,
            max_retries=0,
        )
    if config.name == "anthropic":
        return Anthropic(
            api_key=config.api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )
    raise ProviderConfigError("Unsupported model provider")
