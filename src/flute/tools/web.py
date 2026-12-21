"""Web search and page reading through Exa."""

from __future__ import annotations

from flute.errors import ToolError
from flute.security import check_public_url
from flute.tools.base import Param, Tool, ToolContext


def tools(ctx: ToolContext) -> list[Tool]:
    rd = ctx.redactor

    def web_search(query: str, num_results: int = 5) -> str:
        rd.guard_outbound("web search", query)
        n = max(1, min(num_results, 8))
        try:
            res = ctx.exa().search(query, type="auto", num_results=n, contents={"highlights": True})
        except Exception as e:  # noqa: BLE001  network/SDK errors become recoverable tool errors
            raise ToolError(f"Search failed: {e}") from e
        if not res.results:
            return "No results."
        out = []
        for i, r in enumerate(res.results, 1):
            ctx.sources[r.url] = r.title or r.url
            hl = " ... ".join(getattr(r, "highlights", None) or [])[:700]
            date = (getattr(r, "published_date", None) or "")[:10]
            out.append(f"[{i}] {r.title or '(untitled)'}\n    url: {r.url}\n    published: {date or 'unknown'}\n    {hl}")
        return "\n".join(out)

    def read_url(url: str) -> str:
        url = check_public_url(url)
        rd.guard_outbound("URL fetch", url)
        try:
            res = ctx.exa().get_contents([url], text={"max_characters": 8000})
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"Fetch failed: {e}") from e
        if not res.results:
            raise ToolError("No content returned for that URL.")
        r = res.results[0]
        ctx.sources[r.url] = r.title or r.url
        return f"title: {r.title}\nurl: {r.url}\n\n{r.text or ''}"

    on, why = bool(ctx.cfg.exa_api_key), "EXA_API_KEY not set"
    return [
        Tool("web_search", "Search the web. Returns titles, urls, dates and highlighted passages.",
             {"query": Param(str, True, "specific search query"),
              "num_results": Param(int, False, "1-8, default 5")},
             web_search, available=on, unavailable_reason=why),
        Tool("read_url", "Read the main text of a public web page found via web_search.",
             {"url": Param(str, True, "http(s) url")}, read_url, available=on, unavailable_reason=why),
    ]
