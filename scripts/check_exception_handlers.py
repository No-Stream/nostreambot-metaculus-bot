"""Ruff BLE001 permits logging and continuing. Require an explanation for that recovery too."""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path


def _broad(expr: ast.expr | None) -> bool:
    if isinstance(expr, ast.Tuple):
        return any(_broad(item) for item in expr.elts)
    return expr is None or ast.unparse(expr) in {
        "Exception",
        "BaseException",
        "builtins.Exception",
        "builtins.BaseException",
    }


def violations(source: str) -> Iterator[int]:
    lines = source.splitlines()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ExceptHandler) or not _broad(node.type):
            continue
        if isinstance(node.body[-1], ast.Raise) and not any(
            isinstance(child, (ast.Return, ast.Break, ast.Continue)) for child in ast.walk(node)
        ):
            continue
        header = lines[node.lineno - 1 : max(node.lineno, node.body[0].lineno - 1)]
        if not any(line.partition("# HARNESS-SCAN-EXEMPT-broad-except")[2].strip(" #:—-") for line in header):
            yield node.lineno


def main() -> int:
    failed = False
    paths = list(Path().glob("*.py"))
    for root in ("metaculus_bot", "scripts", "tests", "notebooks"):
        paths.extend(Path(root).rglob("*.py"))
    for path in paths:
        for line in violations(path.read_text(encoding="utf-8")):
            failed = True
            sys.stderr.write(f"{path}:{line}: Catch specific exceptions or document a mandatory fallback.\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
