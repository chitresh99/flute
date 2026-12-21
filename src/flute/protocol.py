"""JSON protocol between flute and the model.

We do not depend on native function calling. Free and small models are uneven at it,
and a plain-text JSON protocol works on any chat model. The cost is that we must parse
defensively and repair, which is what this module does.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any, Callable

from flute.errors import LLMError
from flute.llm import LLM, LLMReply, assistant_message


def extract_json(text: str) -> dict[str, Any]:
    """Return the first top-level JSON object in text. Handles code fences, prose around
    the object, and braces inside strings."""
    if not text:
        raise ValueError("empty reply")
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    for blob in fenced + [text]:
        for start in [m.start() for m in re.finditer(r"\{", blob)]:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(blob)):
                ch = blob[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        with contextlib.suppress(json.JSONDecodeError):
                            obj = json.loads(blob[start:i + 1])
                            if isinstance(obj, dict):
                                return obj
                        break
    raise ValueError("no valid JSON object found")


def ask_json(
    llm: LLM,
    messages: list[dict[str, Any]],
    validate: Callable[[dict[str, Any]], dict[str, Any]],
    repairs: int = 2,
) -> tuple[dict[str, Any], LLMReply]:
    """Call the model, parse and validate JSON, and ask it to repair its output on failure.
    Mutates nothing the caller owns: repair turns live in a local copy."""
    convo = list(messages)
    last_err = ""
    for _ in range(repairs + 1):
        reply = llm.chat(convo)
        try:
            return validate(extract_json(reply.content)), reply
        except (ValueError, TypeError, KeyError) as e:
            last_err = str(e)
            convo += [
                assistant_message(reply),
                {"role": "user", "content": f"Your reply was not usable: {last_err}. "
                                            "Reply again with ONLY one valid JSON object in the required format."},
            ]
    raise LLMError(f"Model did not produce valid JSON after {repairs} repairs: {last_err}")
