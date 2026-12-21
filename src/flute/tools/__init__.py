"""Tool registry. To add an integration, write a module with a tools(ctx) function
and add it to MODULES."""

from __future__ import annotations

from flute.tools import basics, calendar_ics, files, mail, notion, web
from flute.tools.base import Param, Tool, ToolContext

MODULES = [basics, web, files, calendar_ics, mail, notion]


def build_tools(ctx: ToolContext) -> dict[str, Tool]:
    registry: dict[str, Tool] = {}
    for module in MODULES:
        for tool in module.tools(ctx):
            if tool.name in registry:
                raise ValueError(f"Duplicate tool name {tool.name!r}")
            registry[tool.name] = tool
    return registry


__all__ = ["Param", "Tool", "ToolContext", "build_tools"]
