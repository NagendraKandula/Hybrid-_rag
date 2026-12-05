"""Deterministic financial calculator. The LLM never does arithmetic itself."""
import ast
import math
import operator as op

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_UN = {ast.USub: op.neg, ast.UAdd: op.pos}


def growth(old: float, new: float) -> float:
    """Percent change from old to new."""
    return (new - old) / old * 100


def cagr(begin: float, end: float, years: float) -> float:
    return ((end / begin) ** (1 / years) - 1) * 100


def pct(part: float, whole: float) -> float:
    return part / whole * 100


_FUNCS = {"growth": growth, "cagr": cagr, "pct": pct, "round": round, "abs": abs, "min": min,
          "max": max, "sum": lambda *a: sum(a), "sqrt": math.sqrt, "avg": lambda *a: sum(a) / len(a)}


def evaluate(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("Exponent too large")
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("Unsupported expression. Use numbers, + - * / ** %, and "
                         "growth(old,new), cagr(begin,end,years), pct(part,whole), avg, sum, min, max, round.")
    result = ev(ast.parse(expr.strip(), mode="eval").body)
    return round(result, 6) if isinstance(result, float) else result
