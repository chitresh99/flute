"""Model client: OpenRouter through the OpenAI SDK, with flute's own retry policy."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

from flute import APP
from flute.config import Config
from flute.errors import ConfigError, LLMError


@dataclass
class LLMReply:
    content: str
    reasoning_details: Any = None
    model: str = ""


class LLM(Protocol):
    calls: int
    prompt_tokens: int
    completion_tokens: int

    def chat(self, messages: list[dict[str, Any]]) -> LLMReply: ...


class OpenRouterLLM:
    """OpenRouter via the OpenAI SDK.

    Failure handling, in order of how often it happens with free models:
      * 429 rate limits and 5xx from upstream -> exponential backoff with jitter
      * 200 OK with an empty completion       -> retry (common with free tiers)
      * 200 OK with an error body, no choices -> retry
      * 400 because reasoning is unsupported  -> retry once with reasoning off
      * 401/403/other 4xx                     -> fail fast, retrying will not help
    """

    def __init__(self, cfg: Config, max_attempts: int = 5) -> None:
        from openai import OpenAI

        if not cfg.openrouter_api_key:
            raise ConfigError("OPENROUTER_API_KEY is not set. Add it to your .env file.")
        self.cfg = cfg
        self.max_attempts = max_attempts
        self.reasoning = cfg.reasoning
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=cfg.openrouter_api_key,
            timeout=120,
            max_retries=0,  # we own retry policy, so the SDK must not retry underneath us
            default_headers={"X-Title": APP},
        )
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(self, messages: list[dict[str, Any]]) -> LLMReply:
        import openai

        last_err: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            extra: dict[str, Any] = {}
            if self.reasoning:
                extra["reasoning"] = {"enabled": True}
            if self.cfg.fallback_models:
                extra["models"] = [self.cfg.model, *self.cfg.fallback_models]
            try:
                self.calls += 1
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self.cfg.temperature,
                    extra_body=extra,
                )
            except openai.BadRequestError as e:
                if self.reasoning and "reason" in str(e).lower():
                    self.reasoning = False
                    last_err = e
                    continue
                raise LLMError(f"Bad request to model: {e}") from e
            except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
                raise LLMError(f"OpenRouter rejected the API key: {e}") from e
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
                    openai.InternalServerError) as e:
                last_err = e
                self._backoff(attempt)
                continue
            except openai.APIStatusError as e:
                if e.status_code >= 500:
                    last_err = e
                    self._backoff(attempt)
                    continue
                raise LLMError(f"Model API error {e.status_code}: {e}") from e

            if resp.usage:
                self.prompt_tokens += resp.usage.prompt_tokens or 0
                self.completion_tokens += resp.usage.completion_tokens or 0
            if not resp.choices:
                last_err = LLMError(f"No choices returned: {getattr(resp, 'model_extra', None)}")
                self._backoff(attempt)
                continue
            msg = resp.choices[0].message
            content = (msg.content or "").strip()
            if not content:
                last_err = LLMError("Model returned an empty completion.")
                self._backoff(attempt)
                continue
            rd = getattr(msg, "reasoning_details", None) or (msg.model_extra or {}).get("reasoning_details")
            return LLMReply(content=content, reasoning_details=rd, model=resp.model or self.cfg.model)
        raise LLMError(f"Model failed after {self.max_attempts} attempts: {last_err}")

    @staticmethod
    def _backoff(attempt: int) -> None:
        time.sleep(min(30.0, 2 ** attempt) * (0.5 + random.random() / 2))


def assistant_message(reply: LLMReply) -> dict[str, Any]:
    """Preserve reasoning_details unmodified so the model can continue its reasoning next turn."""
    m: dict[str, Any] = {"role": "assistant", "content": reply.content}
    if reply.reasoning_details:
        m["reasoning_details"] = reply.reasoning_details
    return m
