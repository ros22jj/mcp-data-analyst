"""LLM wrapper. The rest of the project only knows the `LLMClient` interface,
so swapping Groq for Claude / Gemini / OpenAI means writing one new class here.

Message format is OpenAI-style (Groq speaks it natively):
    {"role": "system" | "user" | "assistant" | "tool", "content": "...", ...}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import groq
import httpx

from . import config


class LLMError(RuntimeError):
    """Problem talking to the LLM. The message is safe to show to the end user."""


class LLMMalformedToolCall(LLMError):
    """The model produced a broken tool call (happens with open-source models). Retryable."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMReply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMReply: ...


class GroqClient:
    """Groq (OpenAI-compatible) chat client with tool calling."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
    ) -> None:
        self.model = model or config.GROQ_MODEL
        self._client = groq.AsyncGroq(
            api_key=api_key or config.GROQ_API_KEY,
            max_retries=max_retries,  # the SDK backs off automatically on 429 / 5xx
            http_client=http_client,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMReply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 1500,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except groq.AuthenticationError as e:
            raise LLMError("Groq API key is missing or invalid. Check GROQ_API_KEY in .env.") from e
        except groq.RateLimitError as e:
            raise LLMError(
                "Groq rate limit reached (free tier). Wait about a minute and try again."
            ) from e
        except groq.BadRequestError as e:
            text = str(e)
            if "tool_use_failed" in text or "Failed to call a function" in text:
                raise LLMMalformedToolCall("The model produced a malformed tool call.") from e
            raise LLMError(f"Groq rejected the request: {getattr(e, 'message', text)[:300]}") from e
        except groq.APIConnectionError as e:
            raise LLMError("Could not reach Groq. Check your internet connection.") from e
        except groq.APIStatusError as e:
            raise LLMError(f"Groq API error (HTTP {e.status_code}).") from e

        msg = resp.choices[0].message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                raise LLMMalformedToolCall("Tool arguments were not valid JSON.") from e
            if not isinstance(args, dict):
                raise LLMMalformedToolCall("Tool arguments must be a JSON object.")
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return LLMReply(content=msg.content, tool_calls=calls)
