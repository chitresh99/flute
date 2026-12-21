"""Workspace file tools. Every path goes through the sandbox."""

from __future__ import annotations

from flute.errors import ToolError
from flute.tools.base import Param, Tool, ToolContext

MAX_BYTES = 1_000_000


def tools(ctx: ToolContext) -> list[Tool]:
    sb = ctx.sandbox

    def write_file(path: str, content: str, overwrite: bool = False) -> str:
        p = sb.resolve(path)
        if len(content.encode("utf-8")) > MAX_BYTES:
            raise ToolError("Content exceeds 1 MB limit.")
        if p.exists() and not overwrite:
            raise ToolError(
                f"{path} already exists. Pass overwrite=true to replace it."
            )
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        ctx.add_artifact(sb.display(p))
        return f"Wrote {len(content)} chars to {sb.display(p)}"

    def read_file(path: str) -> str:
        p = sb.resolve(path)
        if not p.is_file():
            raise ToolError(f"{path} does not exist.")
        return p.read_text(encoding="utf-8", errors="replace")

    def list_files() -> str:
        files = [
            sb.display(p)
            for p in sorted(sb.root.rglob("*"))
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(sb.root).parts)
        ]
        return "\n".join(files) if files else "(workspace is empty)"

    return [
        Tool(
            "write_file",
            "Write a text file (md, txt, csv, json, py, ...) into the workspace.",
            {
                "path": Param(str, True, "relative path like reports/summary.md"),
                "content": Param(str, True, "full file content"),
                "overwrite": Param(bool, False, "replace an existing file"),
            },
            write_file,
            mutates=True,
        ),
        Tool(
            "read_file",
            "Read a text file from the workspace.",
            {"path": Param(str, True, "relative path")},
            read_file,
        ),
        Tool("list_files", "List files in the workspace.", {}, list_files),
    ]
