#testing fallbacks for consistent misreading of equals signs

from sympy import Eq, solve, symbols
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application

x = symbols("x")
T = standard_transformations + (implicit_multiplication_application,)  # "3x" mean 3*x


def solve_step(s):
    """solve one step like '3x=9'; returns the set of x values, or None if it can't be read"""
    try:
        left, right = s.split("=")
        return set(solve(Eq(parse_expr(left, transformations=T), parse_expr(right, transformations=T)), x))
    except Exception:
        return None


def fix_equals(s, prev=None):
    """if a step has no '=', try each '-' as the '=' and keep the one that makes sense"""
    if "=" in s:
        return s
    options = [s[:i] + "=" + s[i + 1:] for i, c in enumerate(s) if c == "-"]  # every '-' swapped for '='
    readable = [o for o in options if solve_step(o)]  # ones sympy can solve
    for o in readable:
        if prev and solve_step(o) == prev:
            return o  # matches the previous step's answer (good)
    return readable[-1] if readable else s  # otherwise choose the last readable one, or give up