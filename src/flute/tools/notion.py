"""Notion search and page creation. Page creation is a side effect: requires user approval."""

from __future__ import annotations

import re
from typing import Any

from flute.errors import ToolError
from flute.tools.base import Param, Tool, ToolContext

NOTION_VERSION = "2022-06-28"


def tools(ctx: ToolContext) -> list[Tool]:
    cfg, rd = ctx.cfg, ctx.redactor

    def _call(method: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        try:
            r = httpx.request(
                method,
                f"https://api.notion.com/v1{path}",
                json=payload,
                timeout=30,
                headers={
                    "Authorization": f"Bearer {cfg.notion_token}",
                    "Notion-Version": NOTION_VERSION,
                },
            )
        except httpx.HTTPError as e:
            raise ToolError(f"Notion request failed: {e}") from e
        if r.status_code >= 400:
            raise ToolError(f"Notion API {r.status_code}: {r.text[:300]}")
        return r.json()

    def notion_search(query: str) -> str:
        rd.guard_outbound("Notion search", query)
        data = _call("POST", "/search", {"query": query, "page_size": 8})
        out = []
        for item in data.get("results", []):
            title = ""
            if item.get("object") == "page":
                for prop in (item.get("properties") or {}).values():
                    if prop.get("type") == "title":
                        title = "".join(
                            t.get("plain_text", "") for t in prop.get("title", [])
                        )
            else:
                title = "".join(t.get("plain_text", "") for t in item.get("title", []))
            out.append(
                f"- [{item.get('object')}] {title or '(untitled)'}  id={item.get('id')}  url={item.get('url')}"
            )
        return (
            "\n".join(out)
            if out
            else "No pages shared with this integration match that query."
        )

    def notion_create_page(parent_page_id: str, title: str, content: str) -> str:
        rd.guard_outbound("Notion page", title, content)
        paras = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        chunks = [p[i : i + 1900] for p in paras for i in range(0, len(p), 1900)][:100]
        blocks = [
            {
                "object": "block",
                "type": "paragraph",
                "paragraph": {"rich_text": [{"type": "text", "text": {"content": c}}]},
            }
            for c in chunks
        ]
        data = _call(
            "POST",
            "/pages",
            {
                "parent": {"page_id": parent_page_id},
                "properties": {
                    "title": {"title": [{"text": {"content": title[:200]}}]}
                },
                "children": blocks,
            },
        )
        return f"Created Notion page {title!r}: {data.get('url')}"

    on, why = bool(cfg.notion_token), "NOTION_TOKEN not set"
    return [
        Tool(
            "notion_search",
            "Search pages shared with the Notion integration.",
            {"query": Param(str, True, "words in the page title")},
            notion_search,
            available=on,
            unavailable_reason=why,
        ),
        Tool(
            "notion_create_page",
            "Create a Notion page under an existing parent page (get its id from notion_search).",
            {
                "parent_page_id": Param(str, True, "parent page id"),
                "title": Param(str, True, "page title"),
                "content": Param(
                    str, True, "plain text; blank lines separate paragraphs"
                ),
            },
            notion_create_page,
            side_effect=True,
            mutates=True,
            available=on,
            unavailable_reason=why,
        ),
    ]
