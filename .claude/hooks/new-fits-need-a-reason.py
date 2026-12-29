#!/usr/bin/env python3
"""
After an edit to product code, say whether a NEW fit appeared.

Why this exists: the leakage rule in CLAUDE.md is broken by one-line changes
that leave the whole test suite green, because nothing in the suite asserts
how many things get fitted or where. The check-the-leakage-rule skill asks a
reader to grep for fits and compare against a remembered list, which only
helps the reader who remembers to run it. This runs whether or not anyone
remembers.

What it does NOT do, and cannot: decide whether a fit is wrong. A fit is a
leak only if it sees data it should not, and that depends on where the split
is. This tells you a fit is new and makes you look. The looking is yours.

Exit 2 so the message reaches the agent rather than the void.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import sys

FITTING_METHODS = frozenset(
    {"fit", "fit_transform", "fit_predict", "fit_resample", "partial_fit"}
)
# Module-level sklearn helpers that compute a statistic with no `fit` in the
# name. Kept in step with _FITTING_FUNCTIONS in agents/code_generator.py.
FITTING_FUNCTIONS = frozenset(
    {
        "scale",
        "minmax_scale",
        "maxabs_scale",
        "robust_scale",
        "normalize",
        "quantile_transform",
        "power_transform",
    }
)
WATCHED = ("agents", "core", "pipeline", "api", "sandbox")


def fits_in(path: pathlib.Path, root: pathlib.Path) -> dict[str, int]:
    """Every fitting call in one file, as key -> line number."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return {}  # mid-edit or unreadable: not our business

    rel = path.relative_to(root).as_posix()
    found: dict[str, int] = {}

    def walk(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                walk(child, scope + (child.name,))
                continue
            if isinstance(child, ast.Call):
                name = None
                func = child.func
                if isinstance(func, ast.Attribute) and (
                    func.attr in FITTING_METHODS or func.attr in FITTING_FUNCTIONS
                ):
                    name = func.attr
                elif isinstance(func, ast.Name) and func.id in FITTING_FUNCTIONS:
                    name = func.id
                if name:
                    where = ">".join(scope) if scope else "<module>"
                    found[f"{rel}::{where}::{name}"] = child.lineno
            walk(child, scope)

    walk(tree, ())
    return found


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0

    edited = (payload.get("tool_input") or {}).get("file_path") or ""
    if not edited.endswith(".py"):
        return 0

    # Deliberately NOT gated on whether the edited file sits in a watched
    # folder. Working out where an edited path lives is the one thing here that
    # can fail quietly: a Git Bash path like /c/Users/... resolves to
    # C:\c\Users\... on Windows Python, relative_to() raises, and a hook that
    # returns 0 on its own confusion looks installed while checking nothing.
    # Caught by planting a real leak and watching the hook stay silent. So the
    # scan below is the gate: it only ever reads the watched folders, finds
    # nothing on a clean repo, and costs a few milliseconds.
    root = pathlib.Path(
        os.environ.get("CLAUDE_PROJECT_DIR") or pathlib.Path.cwd()
    ).resolve()

    baseline_path = root / ".claude" / "hooks" / "known-fits.json"
    try:
        allowed = json.loads(baseline_path.read_text(encoding="utf-8"))["allowed"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        # Say so rather than returning 0. Without the baseline this hook has
        # nothing to compare against and is checking nothing, which is worth
        # more noise than a false negative: the whole point is to not look
        # installed while asleep.
        sys.stderr.write(
            f"\nThe leakage hook cannot read its baseline "
            f"(.claude/hooks/known-fits.json): {type(exc).__name__}. "
            f"Until it is restored, nothing is watching for new fits.\n"
        )
        return 2

    current: dict[str, int] = {}
    for folder in WATCHED:
        base = root / folder
        if base.is_dir():
            for py in sorted(base.rglob("*.py")):
                current.update(fits_in(py, root))

    new = {k: v for k, v in current.items() if k not in allowed}
    if not new:
        return 0

    lines = [
        "",
        f"{len(new)} fit(s) in product code that known-fits.json does not list:",
        "",
    ]
    for key, lineno in sorted(new.items()):
        path, where, method = key.split("::")
        lines.append(f"  {path}:{lineno}  .{method}()  in {where}")
    lines += [
        "",
        "This does not mean it is wrong. It means nobody has written down why",
        "it is right. A fit leaks only if it sees rows it should not, so go and",
        "look at where the split happens relative to this call:",
        "",
        "  - fitted on the training split, or inside a Pipeline that is -> fine",
        "  - fitted on the whole frame before train_test_split -> that is the",
        "    bug ADR 0002 exists to prevent, and the test suite will not catch it",
        "",
        "If it is safe, add the key to .claude/hooks/known-fits.json with a",
        "sentence saying why. If you cannot write that sentence, that is the",
        "answer.",
        "",
    ]
    sys.stderr.write("\n".join(lines))
    return 2


if __name__ == "__main__":
    sys.exit(main())
