# microRTS Rust Migration — Status

Branch: `rust-migration/deepseekV41Flash-1017`
Plan: [`docs/migration/RUST_MIGRATION_PLAN.md`](RUST_MIGRATION_PLAN.md)
Performance: [`docs/engine/PERFORMANCE.md`](../engine/PERFORMANCE.md)

## Summary

The simulation core of microRTS has been ported to Rust with a differential test suite
against the Java master branch and a performance suite comparing both engines. The Rust
engine is faster than the Java engine on every measured workload (1.3×–8.7×), and the
deterministic differential matrix is byte-identical to Java for the tested workloads.

## Completed

| Area | Rust location | Verification |
| --- | --- | --- |
| Unit types, units, players, UTT v1/v2/v3 | `rust/crates/microrts/src/units.rs` | balance-field unit tests + XML/JSON round trips |
| Maps, terrain, spatial queries, cloning | `pgs.rs` | all 140 maps load; XML/JSON round trips |
| Unit actions, ETA, execution, resource usage | `action.rs` | action-order and execution tests; all-map action diff |
| Player actions and enumeration | `action.rs` | generator order/size matches Java; deterministic policy |
| GameState issue/issueSafe/cycle/clone | `state.rs` | state differential matrix; conflict-policy tests |
| Move conflict policies 1/2/3 | `state.rs` + Java-random LCG | differential matrix including random/alternating |
| Partial observability + tensors | `observation.rs` | 140-map observation differential + unit tests |
| State/action/UTT XML+JSON | `units.rs`, `pgs.rs`, `state.rs` | Java reads Rust state JSON/XML; Rust reads Java state |
| Trace XML record/replay | `trace.rs` | Java trace → Rust replay equals Java state; Rust trace → Java replay |
| Headless match runner | `game.rs` | matches and trace round trips |
| AI trait + RandomAI/RandomBiasedAI/PassiveAI | `ai.rs` | legal-action tests; seeded deterministic streams |
| CLI | `src/bin/microrts.rs` | run, trace, state export, trace replay |
| Differential harness | `rust/scripts/differential.ps1` | default matrix + full-map matrix |
| Action-order harness | `rust/scripts/action_diff.ps1` | 420/420 all-map cases |
| Benchmarks | `rust/scripts/benchmark.ps1`, `src/bin/benchmark.rs` | Java vs Rust table |

## Differential evidence

- Action generation: **420/420** cases matched (140 maps × UTT versions 1/2/3), comparing
  every legal action for every owned unit in order. Re-run after the performance
  optimization with `rust/scripts/action_diff.ps1`.
- State simulation, default suite: **108/108** cases matched (12 representative maps ×
  3 UTT versions × 3 conflict policies, 800 cycles, deterministic policy).
- State simulation, full suite: **1,260/1,260** cases matched (all 140 maps × 3 UTT versions
  × 3 conflict policies, 800 cycles each). Log:
  [`docs/testing/full-differential.log`](../testing/full-differential.log).
- Observations: **140/140** maps matched for fully and partially observable tensors in the
  all-map sweep; default matrix **36/36** additional cases after the final optimization.
- Final release run: `cargo test --release` green; default differential **108/108** state
  cases, **36/36** observation cases, **0** interop failures.
- Trace interoperability: Java-authored trace replayed by Rust produces a state that Java's
  `GameState.equals` accepts; Java reads and replays Rust-authored traces and states.
- Golden tests: four Java-generated deterministic simulations are checked into
  `rust/crates/microrts/tests/golden/` and run by `cargo test`.

## Performance summary

From `docs/engine/PERFORMANCE.md` (i7-12700K, Windows 11, JDK 21, Rust 1.100.1):

| Workload | Rust speedup |
| --- | ---: |
| Map load | 8.69× |
| Clone | 4.57× |
| Legal actions | 1.63× |
| Full observation | 1.58× |
| Partial observation | 1.27× |
| Step | 4.68× |
| Full matches | 3.32×–4.72× |

## Intentional differences / deferred work

- `clone_issue` shares the physical state through `Arc` and uses copy-on-write on later
  mutation. Java shares a mutable map; Rust's behavior is safe and identical on the
  evaluate-only path used by search AIs.
- `RandomAI` uses an explicit per-instance `JavaRandom` stream. Java's stock `RandomAI`
  allocates a clock-seeded `Random` per call, which is not reproducible; the Rust version
  is deliberately reproducible.
- Zip-compressed traces (`Trace.toZip/fromZip`) are deferred.
- GUI, networking/JNI, tournament code, and the 300+ research AIs under `src/ai` are out of
  scope for the core migration. The `AI` trait and baseline controllers are the adapter
  point for porting them.
- `UnitAction::Display` prints a numeric unit-type placeholder because the action does not
  carry the UTT name; XML/JSON output uses real names.

## Reproduce

```powershell
cd rust

# Unit, map, golden and trace tests
cargo test --release

# Differential suite (compiles Java core and drives both engines)
powershell -ExecutionPolicy Bypass -File scripts/differential.ps1 -CheckObservations

# Full 140-map matrix (slower)
powershell -ExecutionPolicy Bypass -File scripts/differential.ps1 -Full -SkipBuild

# Benchmark comparison
powershell -ExecutionPolicy Bypass -File scripts/benchmark.ps1
```

Example CLI use:

```powershell
cargo run --release --bin microrts -- --map ../maps/8x8/basesWorkers8x8.xml `
  --max-cycles 1000 --seed 7 --trace target/trace.xml --state-json target/state.json
cargo run --release --bin microrts -- --replay target/trace.xml
```
