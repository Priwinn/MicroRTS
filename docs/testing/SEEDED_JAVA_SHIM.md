# Seeded Java RNG shim (non-original)

This directory and build output are **benchmark-only**. The original Java
source tree under `src/` is unchanged. Every copied class under
`rust/tools/java/seeded/src/` begins with a `NON-ORIGINAL BENCHMARK SHIM`
header.

## Purpose

The native Java stochastic AIs use unseeded `new Random()` instances, so their
action streams are not comparable with Rust even when the Rust side is seeded.
The shim replaces those constructors with `ai.seeded.Rng.newRandom()` in a
shadow classpath, leaving the reference implementation untouched.

## Build and run

```powershell
# Build the shim classes into rust/target/java-classes-seeded
./rust/scripts/build_seeded_java.ps1

# Shadow the original classes (seeded directory must come first)
$cp = "rust\target\java-classes-seeded;rust\target\java-classes;lib\*;lib\bots\*"
java -cp $cp AiDump maps/8x8/basesWorkers8x8.xml 1 1 12345 5 1 1 ai.RandomAI ai.PassiveAI
```

`AiDump` detects `ai.seeded.Rng` on the classpath and seeds it from the `seed`
argument. If the class is absent, normal Java behavior is unchanged.

## RNG ownership modes

| Mode | Env | Behavior |
| --- | --- | --- |
| counter (default) | none | every `new Random()` gets `new Random(seed + counter++)` |
| shared | `AI_SEEDED_RNG_SHARED=true` | all sites share one `Random` |
| same | `AI_SEEDED_RNG_SAME=true` | every site gets a fresh `Random(seed)` |

Use `AI_ITERATIONS_BUDGET=N` in both drivers to compare fixed search work
instead of wall-clock budgets.

## Current status

- `RandomAI` matches Java **exactly** for action and state hashes with
  `AI_SEEDED_RNG_SHARED=true`.
- `RandomBiasedAI`, `MonteCarlo` and the MCTS variants still differ. The base
  `java.util.Random` stream matches; the remaining differences are per-AI RNG
  ownership and call order (for example Java's static `MCTSNode.r` versus
  Rust's per-AI RNG, and Java's local `new Random()` in
  `PlayerActionGenerator.getRandom()`).
- These controllers are therefore still **not** part of the exact standard
  matrix. The standard `252/252` gate remains deterministic-only.

## Rules

- Do not use the shim for normal verification or performance measurements.
- Do not edit `src/` to make a shim class compile; report the mismatch instead.
- Keep every shim file header intact.
