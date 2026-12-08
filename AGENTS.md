# Project instructions

## Shell command timeouts

The project default for every foreground `shell` tool call is **10 minutes
(600000 ms)**. Pass `timeout: 600000` explicitly unless there is a concrete
reason to use a different value. This applies to the main agent and to all
subagents.

- Use a shorter timeout only when the command is intentionally fail-fast or is
  known to finish quickly; state the reason in the message.
- Use a timeout longer than 10 minutes only with a clear justification
  (expected runtime, why a background job is unsuitable) and prefer running the
  command in the background instead.
- Do not use `timeout: 0` (no timeout) for foreground commands without an
  explicit justification.
- Long builds, test suites, servers, and watch processes should run with
  `background: true`. Background jobs have no implicit timeout; set an explicit
  timeout when a bound is required.
- If a command times out, report the elapsed time and the next step instead of
  silently retrying with a longer timeout.
