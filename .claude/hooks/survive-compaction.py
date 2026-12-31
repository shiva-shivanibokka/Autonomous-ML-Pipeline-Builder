#!/usr/bin/env python3
"""PreCompact: spend the one lever on what this repo loses first.

A compaction summary is the only thing an agent carries across the boundary,
and this hook writes the instructions for it. That is one lever, so it should
not be spent on anything the agent can simply re-read.

One thing not verified from inside this repo: that this harness feeds PreCompact
stdout into the summarization prompt. It is documented to, and the hook is
written on that basis, but no test here can force a compaction and read the
result, so it has not been watched working. If a future harness treats this
stdout as transcript-only, the guidance below is inert rather than wrong, and
the fix is to emit it as `hookSpecificOutput.additionalContext`. Said here
because an unverified premise stated confidently is this repo's recurring bug,
and a hook is the last place that should repeat it.

What it deliberately does NOT restate: the leakage rule, the allowed-fits list,
the layout. All of that is in CLAUDE.md, which is read from disk again after
compaction. Repeating it here would buy nothing and crowd out what follows.

What it does spend the lever on, in this repo's order of fragility:

1. The ran/read/could-not-check distinction. A summary flattens "I ran the
   suite and it passed" and "the file says the suite passes" into the same
   confident sentence, and the second one has already been wrong here.

2. The three carve-outs on the leakage rule. The rule compresses to one line
   beautifully -- "preprocessing is fit on training data only" -- and the three
   things it does not cover compress to nothing. An earlier draft of CLAUDE.md
   dropped them and overstated the claim; a summary will do the same thing by
   default. Whichever carve-out was in play must survive by name.

3. Which fits were added, and whether each got a reason. The PostToolUse hook
   flags a new `.fit(` and asks for an entry in known-fits.json. That exchange
   is exactly the kind of open loop a summary closes by forgetting.

4. Whether `selection_basis` was read before any winner was quoted. Above
   50,000 rows the winner is picked on the holdout set, and the sentence
   "model X won" is true in both cases while meaning different things.

Never blocks. A hook that can stop a compaction can strand a session with a
full context and no way out, and nothing here is worth that.
"""

import json
import sys

STDOUT_CAP = 10_000

GUIDANCE = """When you write the summary, keep these separable. Each one is
something this repo has lost across a boundary before.

1. For every claim about this repo's behaviour, say which it is:
   - RAN: you executed it this session and saw the output.
   - READ: a file, a comment or a previous summary says so.
   - COULD NOT CHECK: you tried and something stopped you.
   Do not merge these into one voice. "The suite passes" and "CLAUDE.md says
   the suite passes" are different facts and only one of them is evidence.

2. If the leakage rule came up at all, carry the specific carve-out that was in
   play, by name -- the Feature Engineer's invented features, `scale_pos`
   computed before the split, or CV skipped above 50,000 rows. The rule itself
   is in CLAUDE.md and will be re-read; the carve-outs are what a summary
   drops, and dropping them turns a careful claim into an overstatement.

3. Any `.fit(` added, moved or discussed this session, and whether it has an
   entry in .claude/hooks/known-fits.json with a reason. An unanswered prompt
   from that hook is an open loop -- say it is open.

4. If a winning model was named, whether `selection_basis` was actually read.
   "Model X won on CV" and "model X won on the holdout" are the same sentence
   until someone checks.

5. Any finding not yet written into a file, and any number quoted to the person
   or put in a document, with where it came from.
"""


def main() -> int:
    """Always emit the guidance. Never block, never crash.

    An earlier version guarded only the parse step, then called `.get()` on
    whatever came back and `.strip()` on whatever that returned. A valid JSON
    document that is not an object -- `null`, a list, a string -- and a
    `custom_instructions` that is not a string both raised, and the hook then
    wrote NOTHING. The one lever this hook has was spent on an empty string in
    exactly the cases where something unusual was happening. Printing the
    guidance is the job; the payload is a bonus.
    """
    payload = None
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError, OSError):
        payload = None
    if not isinstance(payload, dict):
        payload = {}

    out = GUIDANCE
    custom = payload.get("custom_instructions")
    if custom is not None and not isinstance(custom, str):
        # Say what arrived rather than dropping it; a non-string here means the
        # harness changed shape, which is worth seeing in the summary.
        custom = repr(custom)
    custom = (custom or "").strip()
    if custom:
        out += f"\nThe author also asked for:\n{custom[:1500]}\n"

    # Encode first, then cut on a character boundary rather than a byte one.
    encoded = out.encode("utf-8")
    if len(encoded) > STDOUT_CAP:
        encoded = out.encode("utf-8")[:STDOUT_CAP].decode("utf-8", "ignore").encode("utf-8")
    sys.stdout.buffer.write(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
