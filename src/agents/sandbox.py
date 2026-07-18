"""A safe arithmetic sandbox for the CodeExecutionAgent (Component #3).

Running arbitrary user code in-process is unsafe, so this module deliberately
supports only what the ``code_execution`` intent most often means in practice —
**evaluating a mathematical expression** — and does it without ever calling
:func:`eval`. The input is parsed to an AST and walked node-by-node against a
strict allowlist:

  * numeric literals and the usual binary/unary arithmetic operators only;
  * a fixed set of pure math functions and constants (``sqrt``, ``sin``, ``pi``…);
  * **no** names, attribute access, indexing, comprehensions, or calls to
    anything outside the allowlist — which blocks ``__import__``, dunder walks,
    and every other sandbox-escape avenue;
  * a node budget and an exponent cap, so a tiny expression like ``9**9**9``
    can't wedge the event loop with a giant integer.

Anything outside this envelope raises :class:`UnsafeExpressionError`, and the
agent reports the boundary honestly rather than pretending to run the code.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable

MAX_NODES = 200  # reject pathologically large expressions outright
MAX_EXPONENT = 1000  # cap `a ** b` so results can't explode in size/time


class UnsafeExpressionError(ValueError):
    """Raised when an expression isn't a safe, self-contained calculation."""


_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": math.pow,
}

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def safe_eval(expression: str) -> float:
    """Evaluate a self-contained arithmetic ``expression`` safely.

    Raises :class:`UnsafeExpressionError` for anything that isn't pure math
    (syntax errors, disallowed nodes, unknown names, or a runaway exponent).
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"not a valid expression: {exc.msg}") from exc

    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise UnsafeExpressionError("expression is too large to evaluate safely")

    return _eval(tree.body)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError("only numeric literals are allowed")
        return node.value

    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise UnsafeExpressionError(f"operator {type(node.op).__name__} not allowed")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise UnsafeExpressionError("exponent too large")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise UnsafeExpressionError(f"unary {type(node.op).__name__} not allowed")
        return op(_eval(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise UnsafeExpressionError("only whitelisted math functions may be called")
        if node.keywords:
            raise UnsafeExpressionError("keyword arguments are not allowed")
        args = [_eval(arg) for arg in node.args]
        return _FUNCTIONS[node.func.id](*args)

    if isinstance(node, ast.Name):
        if node.id not in _CONSTANTS:
            raise UnsafeExpressionError(f"unknown name '{node.id}'")
        return _CONSTANTS[node.id]

    raise UnsafeExpressionError(f"{type(node).__name__} is not allowed")
