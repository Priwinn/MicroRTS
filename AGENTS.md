# Project instructions

## Shell command timeouts

The project default for every foreground `shell` tool call is **2 minutes
(120000 ms)**. Pass `timeout: 120000` explicitly unless there is a concrete
reason to use a different value. This applies to the main agent and to all
subagents.

- Use a timeout longer than 2 minutes only with a clear justification
  (expected runtime, why a background job is unsuitable) and prefer running the
  command in the background instead.
- Do not use `timeout: 0` (no timeout) for foreground commands without an
  explicit justification.
- Long builds, test suites, servers, and watch processes should run with
  `background: true`. Background jobs have no implicit timeout; set an explicit
  timeout when a bound is required.
- If a command times out, report the elapsed time and the next step instead of
  silently retrying with a longer timeout.

## Progress reporting

Main agents and subagents must emit brief progress checkpoints during long
work. Do not go more than roughly **15 minutes of wall-clock time or 15k
generated tokens** without one, whichever comes first. Tasks expected to finish
in a few minutes may simply report at the end.

Checkpoint at natural milestones: after a source/jar audit, after each module or
variant is implemented, before and after long test/build runs, and when a
blocker or important decision appears.

A checkpoint should be 2-5 sentences and state:

- what was completed since the last report,
- what is currently being worked on,
- what comes next,
- blockers or decisions needed, if any,
- a rough ETA when known.

Do not paste full logs or internal reasoning. If a long command is running in
the background, report its status and the next action instead of waiting
silently. Background subagents should end a turn with a checkpoint rather than
disappearing for a long stretch; the parent will resume them.
