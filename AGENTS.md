# Project instructions

Project-specific rules go here. Shared rules live in the global config.

# Gym-RTS conflict logging

The Rust engine prints `Inconsistent actions were executed!` whenever the
factorized action sampler produces a combination the engine rejects. This is a
faithful port of the Java message; do not remove it from the core. It floods
training logs (~309k lines / 11 MB per 1M steps), so filter that exact line at
the job boundary:

```bash
python python/examples/ppo.py ... \
  2> >(grep -vF 'Inconsistent actions were executed!' > "$LOGS/run.err")
```

Keep the unfiltered stderr when debugging action-mask semantics or Java
fidelity. For pure throughput runs, `2>/dev/null` is also acceptable. If the
filtered log contains other lines, treat them as real errors.
