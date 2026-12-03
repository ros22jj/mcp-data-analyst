"""Shared test helpers: a scripted fake LLM and MCP server parameters."""

from __future__ import annotations

import json
import sys

from mcp import StdioServerParameters

from analyst import config
from analyst.llm import LLMReply, ToolCall


def server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "analyst.mcp_server"],
        cwd=str(config.PROJECT_ROOT),
        env={"DATASETS_DIR": str(config.DATASETS_DIR), "DB_PATH": str(config.DB_PATH)},
    )


class FakeLLM:
    """Plays back a script of replies (or exceptions) and records what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[tuple[list, str]] = []

    async def chat(self, messages, tools=None, tool_choice="auto"):
        self.calls.append((json.loads(json.dumps(messages)), tool_choice))
        step = self.script.pop(0)
        if callable(step):
            step = step(messages)
        if isinstance(step, Exception):
            raise step
        return step


def call(name, **args):
    return LLMReply(tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=args)])


def say(text):
    return LLMReply(content=text)
