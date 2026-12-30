"""
tests.test_doc_claims — the docs' test count must match the suite.

This exists because the count drifted the moment two tests were added: it was
written in four places (README three times, CLAUDE.md, and a skill) and every
one of them said 92 while the suite collected 94. Nothing read those files, so
nothing noticed.

Knowing a number is unpinned does not stop it drifting. Pinning it does. Where
a figure can be derived by running a command, prefer a test that runs the
command over a note reminding someone to.
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: Every place a LIVE total is written, and the pattern that finds it there.
#:
#: Not every place a number appears. RESULTS.md records per-commit counts
#: ("83 / 85 / 86 ... at the head", "92 passed at the pin after the fix") and
#: README's working-with-ai-tools line says what the suite was WHEN the leak
#: shipped. Those are history and must not be rewritten to today's figure --
#: doing so would falsify the record this repo's whole argument rests on.
#: The docstring here used to claim it covered every total, which is how
#: README's "92-test suite" read as a stale live count rather than history;
#: that line now says "the then 92-test suite" instead.
CLAIMS = {
    "README.md": (
        r"(\d+) automated tests",
        r"\| (\d+) pytest tests",
        r"#\s*(\d+) tests \(1 skips",
    ),
    "CLAUDE.md": (r"#\s*(\d+) tests: (\d+) pass, 1 skips",),
    ".claude/skills/check-the-leakage-rule/SKILL.md": (r"leave all (\d+) tests green",),
}


def _collected() -> int:
    """How many tests the suite actually has, asked of pytest itself."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    found = re.search(r"(\d+) tests? collected", proc.stdout)
    assert found, f"could not read a collected count from pytest:\n{proc.stdout[-2000:]}"
    return int(found.group(1))


def test_every_documented_test_count_matches_the_suite():
    collected = _collected()
    wrong = []
    for rel, patterns in CLAIMS.items():
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        for pattern in patterns:
            match = re.search(pattern, text)
            assert match, f"{rel}: no count matched {pattern!r} — did the wording change?"
            claimed = int(match.group(1))
            if claimed != collected:
                wrong.append(f"{rel} says {claimed}")
            # Where the file also splits the total into passes, the single
            # skip is the E2B one, pinned by importorskip in test_regressions.
            if match.re.groups == 2:
                passes = int(match.group(2))
                if passes != collected - 1:
                    wrong.append(f"{rel} says {passes} pass, expected {collected - 1}")
    assert not wrong, (
        f"the suite collects {collected} tests, but: {'; '.join(wrong)}. "
        "Update the docs, or fix the suite — do not change this test."
    )
