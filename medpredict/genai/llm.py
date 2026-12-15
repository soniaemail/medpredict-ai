"""LLM gateway (Anthropic Claude) with PHI de-identification and an offline fallback.

* Default model: ``claude-opus-5-5`` (configurable via ``MEDPREDICT_LLM_MODEL``), streamed,
  effort set explicitly, server-side refusal fallbacks enabled (``fallbacks="default"``).
* Every prompt passes through :func:`deidentify` first — only de-identified, minimum-necessary
  data leaves the platform (GDPR art. 5(1)(c), HIPAA minimum-necessary rule). Production use
  with PHI additionally requires a signed DPA/BAA with the model provider.
* Without credentials (or with ``MEDPREDICT_LLM_ENABLED=false``) the gateway reports
  ``available = False`` and callers switch to deterministic templates / extractive answers.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

from medpredict.config import get_settings

log = logging.getLogger(__name__)

_PHI_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"(?:\+\d{1,3}[\s.-]?\(?0?\)?|\b0)[1-9](?:[\s.-]?\d{2}){4}\b"), "[PHONE]"),  # FR / intl
    (re.compile(r"\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), "[PHONE]"),  # US
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\b"), "[DATE]"),
    (re.compile(r"\b[12]\s?\d{2}\s?\d{2}\s?\d{2}\s?\d{3}\s?\d{3}(?:\s?\d{2})?\b"), "[NIR]"),  # French social security no.
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b(?:MRN|IPP|NIP|patient[_ ]?id)[:#\s]*[\w-]+", re.IGNORECASE), "[ID]"),
    (re.compile(r"\b(?:Mr|Mrs|Ms|Dr|M\.|Mme|Mlle)\.?\s+[A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)?"), "[NAME]"),
    (re.compile(r"\b(?:name|nom|patient)\s*[:=]\s*[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)*", re.IGNORECASE), "[NAME]"),
]


def deidentify(text: str) -> str:
    """Rule-based PHI scrubbing (Safe-Harbor style identifiers). Defence in depth: structured
    payloads sent to the LLM are already built from non-identifying fields only."""
    for pattern, repl in _PHI_PATTERNS:
        text = pattern.sub(repl, text)
    return text


@dataclass
class LLMResponse:
    text: str
    model: str
    offline: bool = False
    stop_reason: str | None = None


class LLMClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._client = None

    @property
    def available(self) -> bool:
        if not self.settings.llm_enabled:
            return False
        if not (self.settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            return False  # checked before the (slow, multi-second) SDK import
        return importlib.util.find_spec("anthropic") is not None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key) if self.settings.anthropic_api_key \
                else anthropic.Anthropic()
        return self._client

    def _params(self, system: str, messages: list[dict], max_tokens: int) -> dict:
        clean = [{"role": m["role"], "content": deidentify(m["content"])} for m in messages]
        return {
            "model": self.settings.llm_model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": clean,
            "output_config": {"effort": self.settings.llm_effort},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",  # re-run on a fallback model if the primary declines
        }

    def stream(self, system: str, messages: list[dict], max_tokens: int = 16000) -> Iterator[str]:
        """Yield text deltas. Raises :class:`LLMUnavailable` on API errors so callers can fall back."""
        import anthropic

        try:
            with self.client.beta.messages.stream(**self._params(system, messages, max_tokens)) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
            if final.stop_reason == "refusal":
                yield "\n\n_I can't help with that request. Please consult a qualified clinician._"
            elif final.stop_reason == "max_tokens":
                yield "\n\n_[Response truncated]_"
        except anthropic.AuthenticationError as exc:
            raise LLMUnavailable("Invalid Anthropic credentials") from exc
        except anthropic.RateLimitError as exc:
            raise LLMUnavailable("LLM rate limit reached — retry shortly") from exc
        except anthropic.APIStatusError as exc:
            raise LLMUnavailable(f"LLM API error {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMUnavailable("Cannot reach the LLM API") from exc

    def generate(self, system: str, messages: list[dict], max_tokens: int = 16000) -> LLMResponse:
        text = "".join(self.stream(system, messages, max_tokens))
        return LLMResponse(text=text, model=self.settings.llm_model)


class LLMUnavailable(RuntimeError):
    pass
