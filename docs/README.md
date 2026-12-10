# Documentation index

The docs are grouped by port phase and artifact type. Start with the status
page for the area you care about.

## Migration

Plans, status, and branch comparisons for the Rust port. These are roughly
chronological: the migration plans describe the intended stages, the status
pages record what is implemented, and `BRANCH_COMPARISON.md` compares the
candidate branches.

- [`migration/RUST_MIGRATION_PLAN.md`](migration/RUST_MIGRATION_PLAN.md) — engine/core compatibility contract.
- [`migration/RUST_MIGRATION_STATUS.md`](migration/RUST_MIGRATION_STATUS.md) — current engine/core coverage.
- [`migration/UNIFIED_MIGRATION_PLAN.md`](migration/UNIFIED_MIGRATION_PLAN.md) — unified-core plan.
- [`migration/AI_PORT_PLAN.md`](migration/AI_PORT_PLAN.md) — staged AI port plan.
- [`migration/AI_PORT_STATUS.md`](migration/AI_PORT_STATUS.md) — AI coverage and behavior notes.
- [`migration/BOTS_PORT_PLAN.md`](migration/BOTS_PORT_PLAN.md) — competition-bot port plan.
- [`migration/BRANCH_COMPARISON.md`](migration/BRANCH_COMPARISON.md) — candidate branch comparison.

## AI

### Correctness and Java quirks

Classification of documented Java bugs/quirks/safety deviations, and the
separate corrected variants. Faithful ports use the `<Name>Java` registry name;
corrected variants use the unsuffixed `<Name>`.

- [`ai/correctness/JAVA_QUIRK_CORRECTIONS.md`](ai/correctness/JAVA_QUIRK_CORRECTIONS.md) — central Bug/Quirk/Safety catalog and corrected variants.
- [`ai/correctness/FIXED_ABSTRACTION_VARIANTS.md`](ai/correctness/FIXED_ABSTRACTION_VARIANTS.md) — abstraction/cRush/Coac/mayari audit detail.
- [`ai/correctness/ML_QUIRK_CORRECTIONS.md`](ai/correctness/ML_QUIRK_CORRECTIONS.md) — Bayesian ML model corrections.

### Gym environment

- [`ai/gym/GYM_RTS.md`](ai/gym/GYM_RTS.md) — fast Rust + Python Gym-RTS environment (`rust/crates/microrts-gym`, `python/`), observation/action/reward contract and benchmarks.

### Performance and evaluation

Measured controller performance, corrected-variant comparisons, and head-to-head
results. Benchmark CSVs live in `ai/performance/data/`; the optimization
history is in `ai/performance/optimization/`.

- [`ai/performance/AI_PERFORMANCE.md`](ai/performance/AI_PERFORMANCE.md) — Java-vs-Rust and optimization performance report.
- [`ai/performance/AI_FIXED_PERFORMANCE.md`](ai/performance/AI_FIXED_PERFORMANCE.md) — fixed vs faithful controller timing.
- [`ai/performance/AI_FIXED_WINRATES.md`](ai/performance/AI_FIXED_WINRATES.md) — 100 ms fixed vs faithful win rates.
- [`ai/performance/COAC_MAYARI_EVALUATION.md`](ai/performance/COAC_MAYARI_EVALUATION.md) — Coac/Mayari round-robin across maps (UTT 2).
- [`ai/performance/optimization/STATUS.md`](ai/performance/optimization/STATUS.md) — optimization queue and A/B history.
- `ai/performance/data/` — benchmark CSVs referenced by those reports.

## Engine

Core simulation performance and the unified-core measurements.

- [`engine/PERFORMANCE.md`](engine/PERFORMANCE.md) — engine Java-vs-Rust performance.
- [`engine/UNIFIED_PERFORMANCE.md`](engine/UNIFIED_PERFORMANCE.md) — unified-core performance.

## Testing

Equivalence harnesses, test modes, and the seeded Java RNG shim.

- [`testing/EQUIVALENCE_TEST_MODES.md`](testing/EQUIVALENCE_TEST_MODES.md) — fast/standard/full equivalence modes.
- [`testing/SEEDED_JAVA_SHIM.md`](testing/SEEDED_JAVA_SHIM.md) — seeded Java RNG shim build/use and exactness status.
- `testing/full-differential.log` — archived differential run log.

## Conventions

- Faithful ports keep Java behavior, including documented bugs.
- Corrected controllers use a `*Fixed` suffix and are excluded from the
  Java-exact equivalence matrix.
- Benchmark data is CSV; reports link into `ai/performance/data/` so the
  narrative and raw data stay together.
