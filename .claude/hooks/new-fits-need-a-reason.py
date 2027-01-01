#!/usr/bin/env python3
"""
After an edit, say whether a NEW fit SITE appeared in product code.

Read that sentence literally, because an earlier version of this docstring did
not. It compares the SET OF PLACES that fit something against a list of the
places allowed to. It is blind to an allowed place changing what it fits.

What it catches: a fit appearing somewhere new -- a scaler in `preprocess`, a
bare `scale(df[c])`, a fit at module level, in a class, in a nested function,
in a comprehension. Fourteen such variants were planted and all fourteen were
reported with file, line, method and scope.

What it does NOT catch, and this is the likeliest real regression here:

    -  pipe.fit(X_train, y_train)
    +  pipe.fit(pd.concat([X_train, X_test]), y_all)

The key `model_trainer.py::_train_single_model>_train::fit` is unchanged, so
this hook says nothing. Moving `train_test_split` below the fit is equally
invisible. Verified by planting it and watching the hook exit 0. Nothing here
guards the one fit that already exists going bad -- read the diff.

Nor does it judge a fit. A fit leaks only if it sees rows it should not, which
depends on where the split is. It tells you a site is new and makes you look.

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


def multi_site_blessed(
    current: dict[str, list[int]], allowed: dict[str, str]
) -> dict[str, list[int]]:
    """Blessed keys that now hold more than one call site.

    A reason in `known-fits.json` was written about ONE fit. A second fit in
    the same scope and with the same method name lands on the same key and is
    silently covered by a sentence that was never about it.

    Lives here, beside the scanner, because `mcp_server/server.py` reports the
    same thing to an agent and was re-deriving the rule from the same data --
    and got it wrong by omission: it had `lines` in its payload, did not
    compare their length, and so returned a clean bill on exactly what this
    hook blocks. One predicate, imported, not two copies that agree by luck.
    """
    return {k: sorted(v) for k, v in current.items() if k in allowed and len(v) > 1}


def fits_in(
    path: pathlib.Path, root: pathlib.Path, unreadable: list[str]
) -> dict[str, list[int]]:
    """Every fitting call in one file, as key -> line number."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError) as exc:
        # An unparseable file hides every fit in it. PostToolUse fires after a
        # COMPLETED write, so this is more likely a broken file than a
        # half-typed one -- worth saying rather than swallowing.
        unreadable.append(f"{path.relative_to(root).as_posix()}: {type(exc).__name__}")
        return {}

    rel = path.relative_to(root).as_posix()

    # Line numbers of every call site, per key -- not one line number.
    #
    # This was `dict[str, int]` assigning `child.lineno`, so two call sites
    # sharing a scope AND a method name collapsed to one entry and the later
    # line won. A brand-new fit added inside an already-blessed scope was
    # therefore completely invisible: planting
    # `pipe.named_steps['prep'].fit(pd.concat([X_train, X_test]))` three lines
    # above the blessed `pipe.fit(X_train, y_train)` produced no output at all.
    # Keys still carry no line numbers, so ordinary edits above a fit still do
    # not disturb the baseline -- that part of the design was right.
    found: dict[str, list[int]] = {}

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
                    found.setdefault(f"{rel}::{where}::{name}", []).append(
                        child.lineno
                    )
            walk(child, scope)

    walk(tree, ())
    return found


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0

    # No filter on WHAT was edited, deliberately. An earlier version returned
    # early unless the path ended in ".py", which skipped Foo.PY (importable on
    # this filesystem), notebooks, and -- the one that matters -- every edit
    # made with sed or a heredoc, since those arrive as Bash. A hook that does
    # not run is indistinguishable from one that finds nothing. The scan costs
    # ~150ms, nearly all interpreter startup, over 27 files.
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        tool_input = {}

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

    current: dict[str, list[int]] = {}
    unreadable: list[str] = []
    for folder in WATCHED:
        base = root / folder
        if base.is_dir():
            for py in sorted(base.rglob("*.py")):
                current.update(fits_in(py, root, unreadable))

    new = {k: v for k, v in current.items() if k not in allowed}

    extra = multi_site_blessed(current, allowed)
    if extra:
        lines = "\n".join(
            f"  {k} has {len(v)} call sites (lines {', '.join(map(str, v))})"
            for k, v in sorted(extra.items())
        )
        sys.stderr.write(
            f"\nA fit was added inside a scope that is already in the baseline:\n"
            f"{lines}\n\n"
            f"The reason recorded in .claude/hooks/known-fits.json was written "
            f"about one call site. Say what this one fits, and on what, before "
            f"treating it as covered by that reason.\n"
        )
        return 2
    # A listed fit whose code is gone leaves a reason sentence that will later
    # bless an unrelated fit landing at the same key.
    stale = [k for k in allowed if k not in current]

    if not new:
        if unreadable or stale:
            note = ["", "The leakage hook could not check everything:", ""]
            note += [f"  unreadable: {u}" for u in unreadable]
            note += [f"  listed in known-fits.json but no longer in the code: {k}" for k in stale]
            note.append("")
            sys.stderr.write("\n".join(note))
            return 2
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
    lines += [f"  (unreadable, so unchecked: {u})" for u in unreadable]
    lines += [f"  (stale entry, code gone: {k})" for k in stale]
    sys.stderr.write("\n".join(lines))
    return 2


if __name__ == "__main__":
    sys.exit(main())
