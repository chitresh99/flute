"""Clock and arithmetic tools: the two cheapest ways to stop a model from guessing."""

from __future__ import annotations

import ast
import operator
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from flute.errors import ToolError
from flute.tools.base import Param, Tool, ToolContext

_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float | int:
    """Evaluate arithmetic through an AST whitelist. Never eval()."""

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolError("Exponent too large.")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ToolError("Only numbers and + - * / // % ** ( ) are allowed.")

    if len(expr) > 300:
        raise ToolError("Expression too long.")
    try:
        return ev(ast.parse(expr.replace("^", "**"), mode="eval"))
    except ZeroDivisionError as e:
        raise ToolError("Division by zero.") from e
    except SyntaxError as e:
        raise ToolError(f"Invalid expression: {e.msg}") from e


def tools(ctx: ToolContext) -> list[Tool]:
    def get_time(timezone_name: str = "") -> str:
        if timezone_name:
            try:
                n = ctx.clock.now().astimezone(ZoneInfo(timezone_name))
            except ZoneInfoNotFoundError as e:
                raise ToolError(f"Unknown timezone {timezone_name!r}") from e
            return f"{n:%A, %d %B %Y, %H:%M:%S} {timezone_name} (ISO {n.isoformat(timespec='seconds')})"
        return ctx.clock.describe()

    def calculate(expression: str) -> str:
        return f"{expression} = {safe_eval(expression)}"

    return [
        Tool("get_time", "Current date and time. Optionally in another IANA timezone.",
             {"timezone_name": Param(str, False, "IANA name like Europe/London")}, get_time),
        Tool("calculate", "Exact arithmetic. Use for any math instead of doing it in your head.",
             {"expression": Param(str, True, "e.g. (1200*0.18)+40")}, calculate),
    ]
