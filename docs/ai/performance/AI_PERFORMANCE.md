# AI performance: Java vs Rust

Branch: `rust-migration/ai-ecosystem`.
Companion reports: [`PERFORMANCE.md`](../../engine/PERFORMANCE.md) for the engine core,
[`AI_PORT_STATUS.md`](../../migration/AI_PORT_STATUS.md) for port coverage and correctness.

This report measures the ported controllers, not the game engine. It answers two
questions:

1. With the same fixed computation, how much faster is each Rust controller than
   its Java reference?
2. When a controller is given a 50 ms wall-clock budget per cycle, how much more
   work does Rust complete in that budget?

## Environment

| Item | Value |
| --- | --- |
| CPU | 12th Gen Intel Core i7-12700K (12 cores / 20 threads) |
| OS | Windows 11 Pro 10.0.26200 |
| Java | OpenJDK 21.0.6 LTS (Temurin) |
| Rust | rustc 1.100.1, release profile (fat LTO, one codegen unit) |
| Maps | `maps/8x8/basesWorkers8x8.xml`, `maps/melee14x12Mixed18.xml` |
| Harness | `rust/scripts/ai_benchmark.ps1` |
| Drivers | `rust/tools/java/AiDump.java`, `rust/crates/microrts/examples/ai_dump.rs` |

All matches are mirror matches: the same controller drives both players, with
the same map, unit-type table, conflict policy and seed. Each measured match is
preceded by one discarded Java/Rust warmup match to reduce JIT and page-cache
effects. AI time is the sum of the per-action `TIME` lines emitted for both
players; engine stepping, cloning outside the controller and process startup are
excluded. The Java and Rust totals therefore cover the same number of decisions.

Timing at this granularity is sensitive to JIT state, turbo/thermal behavior and
Windows scheduling. Treat differences below roughly 5% as noise, and treat the
sub-millisecond abstraction totals as order-of-magnitude measurements.

## Final optimized results

Registry names in this report predate the `Java` suffix. Undotted short names
(for example `CoacAI`, `UCT`, `Droplet`) refer to the faithful ports, now
`CoacAIJava`, `UCTJava`, `DropletJava`; dotted Java class names still select
the same faithful implementations.

These are the post-optimization Java-vs-Rust numbers and supersede the
pre-optimization tables later in this report. Raw data:
[`ai_benchmark_fixed_8x8_optimized.csv`](data/ai_benchmark_fixed_8x8_optimized.csv),
[`ai_benchmark_fixed_melee_optimized.csv`](data/ai_benchmark_fixed_melee_optimized.csv),
[`ai_benchmark_time50_optimized.csv`](data/ai_benchmark_time50_optimized.csv),
[`ai_benchmark_time50_first_optimized.csv`](data/ai_benchmark_time50_first_optimized.csv),
[`ai_benchmark_time50_bots_optimized.csv`](data/ai_benchmark_time50_bots_optimized.csv).

### Fixed computation

| Controller family | 8x8 | Melee |
| --- | ---: | ---: |
| Abstraction rushes/defenses/PO (20) | 24â€“42x | 27â€“34x |
| `PGSAI` | 37.8x | 8.4x |
| `RTMinimax` | 80â€“129x | not tractable |
| `IDRTMinimax` | 18.6x | not tractable |
| `ABCD` | 26.0x | not tractable |
| `IDABCD` | 9.9x | 2.7x |
| `AHTNAIJava` | **2.13x** | **2.35x** |
| `PuppetNoPlanJava` | **3.74x** | **1.89x** |
| `CoacAIJava` | 52.7x | 18.4x |
| `MayariJava` | 29.4x | 37.7x |

### 50 ms MCTS first-cycle runs/cycle

| Controller | 8x8 | Melee |
| --- | ---: | ---: |
| `UCTJava` | 4.29x | 2.67x |
| `NaiveMCTS` | 3.76x | 2.84x |
| `TwoPhaseNaiveMCTS` | 4.95x | 3.12x |
| `TwoPhaseNaiveMCTSPerNode` | 4.17x | 3.27x |
| `InformedNaiveMCTS` | **18.97x** | **12.48x** |
| `BS1_NaiveMCTSJava` | 4.39x | 3.02x |
| `BS2_NaiveMCTSJava` | 4.11x | 3.17x |
| `BS3_NaiveMCTSJava` | 4.06x | 5.56x |
| `MLPSMCTSJava` | 3.10x | 3.20x |

### Budget-bound controllers and stochastic bots

| Controller | 8x8 | Melee |
| --- | ---: | ---: |
| `AHTNAIJava` 50 ms | 2.02x | 2.02x |
| `PuppetNoPlanJava` 50 ms | 1.05x | 1.03x |
| `IDABCD` 50 ms | 0.97x | 1.03x |
| `MonteCarlo` 50 ms | 1.11x | 1.10x |

| Bot (50 ms, 8x8) | Ratio |
| --- | ---: |
| `DropletJava` | 1.06x |
| `GuidedRojoA3NJava` | 1.01x |
| `IzanagiJava` | 1.05x |
| `MixedBotJava` | 1.08x |
| `TiamatJava` | 1.00x |

Sub-millisecond Rust totals are timer-resolution limited; use the ranges as
order-of-magnitude figures. The melee table excludes `RTMinimax`,
`IDRTMinimax` and `ABCD`, whose joint-action search does not terminate on the
36-unit map at the fixed settings.

## Fixed-computation benchmark

`-Mode fixed` gives each controller a deterministic computation budget so the
Java and Rust versions explore the same amount of work. The detailed tables in
this section are the initial pre-optimization baseline; see
[Final optimized results](#final-optimized-results) for the current numbers.

| Controller family | Fixed setting |
| --- | --- |
| AHTN | 100 playouts, no wall-clock budget |
| Puppet | 1000 leaves for both the search and plan |
| RTMinimax | lookahead 4 |
| IDRTMinimax | fixed horizon 16 (one complete search per decision) |
| ABCD | depth 2, playout 20 |
| IDABCD | 50 iterations (time budget 0) |
| PGSAI | 20 iterations, lookahead 5, `I=1`, `R=0` |
| Everything else | native deterministic settings |

The run used 40 cycles, seed `12345`, `AI_ISOLATE_UNIT_IDS=1`, and is stored in
[`ai_benchmark_fixed_8x8.csv`](data/ai_benchmark_fixed_8x8.csv).

### 8x8 (`basesWorkers8x8`)

Sorted by observed speedup. `Java` and `Rust` are total controller milliseconds
for both players over the match.

| Controller | Java (ms) | Rust (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `ai.coac.CoacAI` | 45.3 | 0.5 | **89.3x** |
| `ai.abstraction.LightRush` | 4.6 | 0.1 | **83.6x** |
| `ai.abstraction.EMRDeterministico` | 5.2 | 0.1 | **49.1x** |
| `ai.abstraction.EconomyMilitaryRush` | 5.3 | 0.1 | **48.1x** |
| `ai.abstraction.partialobservability.POHeavyRush` | 4.8 | 0.1 | **47.9x** |
| `ai.abstraction.WorkerDefense` | 4.9 | 0.1 | **47.7x** |
| `ai.abstraction.SimpleEconomyRush` | 5.1 | 0.1 | **46.8x** |
| `ai.abstraction.cRush.CRush_V1` | 5.0 | 0.1 | **46.2x** |
| `ai.abstraction.RangedRush` | 4.4 | 0.1 | **45.7x** |
| `ai.abstraction.EconomyRush` | 5.2 | 0.1 | **45.4x** |
| `ai.abstraction.WorkerRushPlusPlus` | 4.8 | 0.1 | **45.3x** |
| `ai.abstraction.LightDefense` | 4.5 | 0.1 | **45.1x** |
| `ai.minimax.RTMiniMax.RTMinimax` | 18.0 | 0.4 | **44.4x** |
| `ai.abstraction.cRush.CRush_V2` | 4.8 | 0.1 | **43.8x** |
| `ai.abstraction.partialobservability.POLightRush` | 4.5 | 0.1 | **43.6x** |
| `ai.abstraction.RangedDefense` | 4.4 | 0.1 | **43.5x** |
| `ai.abstraction.WorkerRush` | 4.5 | 0.1 | **43.0x** |
| `ai.abstraction.HeavyDefense` | 4.5 | 0.1 | **42.9x** |
| `ai.abstraction.partialobservability.PORangedRush` | 4.4 | 0.1 | **41.8x** |
| `ai.abstraction.EconomyRushBurster` | 4.7 | 0.1 | **41.0x** |
| `ai.abstraction.HeavyRush` | 4.5 | 0.1 | **40.5x** |
| `mayariBot.mayari` | 10.4 | 0.3 | **37.2x** |
| `ai.abstraction.partialobservability.POWorkerRush` | 5.1 | 0.1 | **37.0x** |
| `ai.portfolio.portfoliogreedysearch.PGSAI` | 7.3 | 0.4 | **19.2x** |
| `ai.minimax.ABCD.ABCD` | 29.0 | 1.9 | **15.5x** |
| `ai.minimax.RTMiniMax.IDRTMinimax` | 22.4 | 2.1 | **10.5x** |
| `ai.minimax.ABCD.IDABCD` | 85.8 | 16.9 | **5.1x** |
| `ai.puppet.PuppetNoPlan` | 986.1 | 633.6 | **1.56x** |
| `ai.ahtn.AHTNAI` | 582.2 | 640.9 | **0.91x** |

Observations:

- The abstraction layer (rushes, defenses, partial-observability rushes, cRush
  and economy variants) is consistently about **37-49x** faster, with
  `LightRush` an 84x outlier. The Rust totals for these controllers are only
  0.1 ms, so the individual ordering inside that band is not meaningful.
- `CoacAIJava`, `MayariJava`, `RTMinimax` and `PGSAI` are also clear wins.
- Search-heavy minimax ports gain less as more of their time moves into shared
  evaluation and simulation code: `RTMinimax` 44x, `ABCD` 15x, `IDRTMinimax`
  10.5x, `IDABCD` 5.1x.
- `PuppetNoPlan` is only **1.56x** faster on 8x8 and **0.66x** on melee. It
  performs a large fixed number of leaf simulations whose cost is dominated by
  cloned-game-state simulation and tree bookkeeping rather than controller
  logic, and the larger melee state reverses the 8x8 result.
- `AHTNAI` at a fixed 100 playouts is **0.91x** on 8x8 and **0.88x** on melee,
  i.e. slightly slower in Rust. It is not a correctness issue: the AHTN
  standard-profile cases are exact, and the planner statistics are identical
  (max 35 leaves, 510 nodes, depth 70 on 8x8), so both sides do the same search.
  An isolation run with `PLAYOUT_LOOKAHEAD=0` (planner only) measured **0.73x**
  (408 ms Java vs 559 ms Rust), while the normal 100-cycle playout measured
  **0.85-0.91x**. The Rust playout is therefore faster and narrows the gap; the
  regression is constant-factor planner bookkeeping. The port represents each
  decomposition node as `Rc<RefCell<...>>` with a `u64` identity map and copies
  `Vec<MdRef>` subelement/operator lists in hot execution-cycle paths, whereas
  Java uses plain mutable object references and iterates live lists. At this
  small fixed budget those costs exceed the playout savings. AHTN is faster at a
  wall-clock budget (see below), where it can complete its search sooner. Other
  fixed-budget regressions are covered in the melee and stochastic-bot sections.

### Melee (`melee14x12Mixed18`)

The 36-unit melee map is not tractable for the unbounded-branching minimax
controllers at these fixed settings. `RTMinimax` (lookahead 4) did not finish a
40-cycle match (it stalled in a search around game time 21), and both
`IDRTMinimax` (fixed horizon 16) and `ABCD` (depth 2 / playout 20) failed to
finish even a 10-cycle match. The joint-action tree explodes once units spread
out. Those three controllers are therefore measured only on the 8x8 map, where
their fixed-computation results above are valid. `IDABCD` is bounded by its
50-iteration budget and does complete the 40-cycle match.

The remaining 26 controllers are in the table below (40 cycles, seed `12345`,
one warmup, `AI_ISOLATE_UNIT_IDS=1`). The raw data is
[`ai_benchmark_fixed_melee.csv`](data/ai_benchmark_fixed_melee.csv).

| Controller | Java (ms) | Rust (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `ai.abstraction.WorkerRushPlusPlus` | 14.9 | 0.5 | **27.2x** |
| `ai.abstraction.partialobservability.POHeavyRush` | 15.5 | 0.6 | **26.1x** |
| `ai.abstraction.cRush.CRush_V2` | 16.5 | 0.6 | **26.1x** |
| `ai.abstraction.LightDefense` | 14.5 | 0.6 | **25.5x** |
| `ai.abstraction.RangedDefense` | 14.5 | 0.6 | **25.4x** |
| `ai.abstraction.EMRDeterministico` | 15.1 | 0.6 | **25.3x** |
| `ai.abstraction.LightRush` | 14.0 | 0.6 | **25.3x** |
| `ai.abstraction.EconomyMilitaryRush` | 15.4 | 0.6 | **25.2x** |
| `ai.abstraction.HeavyDefense` | 13.8 | 0.6 | **25.1x** |
| `ai.abstraction.SimpleEconomyRush` | 15.4 | 0.6 | **24.8x** |
| `ai.abstraction.cRush.CRush_V1` | 14.1 | 0.6 | **24.7x** |
| `ai.abstraction.partialobservability.PORangedRush` | 14.2 | 0.6 | **24.6x** |
| `ai.abstraction.WorkerDefense` | 14.1 | 0.6 | **23.8x** |
| `ai.abstraction.partialobservability.POLightRush` | 14.0 | 0.6 | **23.5x** |
| `ai.abstraction.WorkerRush` | 12.9 | 0.5 | **23.5x** |
| `ai.coac.CoacAI` | 69.1 | 3.0 | **23.2x** |
| `ai.abstraction.partialobservability.POWorkerRush` | 12.9 | 0.6 | **23.0x** |
| `ai.abstraction.EconomyRushBurster` | 14.0 | 0.6 | **22.2x** |
| `ai.abstraction.HeavyRush` | 13.2 | 0.6 | **21.8x** |
| `ai.abstraction.RangedRush` | 12.2 | 0.6 | **20.9x** |
| `ai.abstraction.EconomyRush` | 14.7 | 0.8 | **19.0x** |
| `mayariBot.mayari` | 107.3 | 12.5 | **8.59x** |
| `ai.portfolio.portfoliogreedysearch.PGSAI` | 135.6 | 47.7 | **2.84x** |
| `ai.minimax.ABCD.IDABCD` | 2317.6 | 2391.8 | **0.97x** |
| `ai.ahtn.AHTNAI` | 4898.4 | 5597.7 | **0.88x** |
| `ai.puppet.PuppetNoPlan` | 3997.1 | 6016.4 | **0.66x** |

Melee observations:

- The abstraction layer remains **19-27x** faster, with the same sub-millisecond
  Rust totals as on 8x8.
- `CoacAIJava` (23x) and `MayariJava` (8.6x) also scale well. `PGSAI` drops from 19x on
  8x8 to **2.8x** here; the 36-unit joint-action state makes each portfolio
  evaluation much more expensive relative to controller bookkeeping.
- `IDABCD` (0.97x), `AHTNAIJava` (0.88x) and `PuppetNoPlanJava` (0.66x) are fixed-budget
  regressions on this map. They are behaviorally exact, but at a fixed
  iteration/playout/leaf count the larger state shifts time into tree
  bookkeeping and cloned-state simulation, where the Rust ports do not have an
  advantage. `PuppetNoPlan`'s 1000-leaf budget is the clearest regression:
  4.0 s Java vs 6.0 s Rust.
- AHTN is again faster under a wall-clock budget (about 2x at 50 ms; see below),
  because the budget lets the faster search finish sooner.


## 50 ms per-cycle benchmark

`-Mode time50` sets `AI_TIME_BUDGET_MS=50`, disables iteration budgets and runs
20 cycles with one warmup. The tables in this section are the initial
pre-optimization baseline; see [Final optimized results](#final-optimized-results)
for the current iteration throughput. Time-budgeted controllers use the full budget when
they have an action to compute, so the useful comparison is not wall time (both
sides are capped) but **how much search each side completes in the budget**.
MCTS controllers report this as `runs per cycle` through
`statisticsString()`; the harness parses it from both drivers.

A full stochastic game diverges quickly between Java and Rust because the Java
MCTS classes use unseedable `Random` instances. Comparing averages over a whole
diverged game would compare different positions. The fair iteration comparison
is therefore the **first cycle**, before divergence, where both sides search the
same initial position with the same 50 ms cap. Those results are in
[`ai_benchmark_time50_first.csv`](data/ai_benchmark_time50_first.csv); each value is
the mean of the two players.

### MCTS runs completed in a 50 ms cycle

| Controller | 8x8 Java | 8x8 Rust | 8x8 ratio | Melee Java | Melee Rust | Melee ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ai.mcts.uct.UCT` | 550 | 1683 | **3.06x** | 51 | 68 | **1.32x** |
| `ai.mcts.naivemcts.NaiveMCTS` | 488 | 1211 | **2.48x** | 34 | 60 | **1.78x** |
| `ai.mcts.naivemcts.TwoPhaseNaiveMCTS` | 404 | 1217 | **3.02x** | 50 | 60 | **1.20x** |
| `ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode` | 367 | 1116 | **3.04x** | 50 | 59 | **1.18x** |
| `ai.mcts.informedmcts.InformedNaiveMCTS` | 86 | 1179 | **13.79x** | 11 | 58 | **5.27x** |
| `ai.mcts.believestatemcts.BS1_NaiveMCTS` | 356 | 1168 | **3.28x** | 43 | 59 | **1.38x** |
| `ai.mcts.believestatemcts.BS2_NaiveMCTS` | 411 | 1196 | **2.91x** | 36 | 58 | **1.62x** |
| `ai.mcts.believestatemcts.BS3_NaiveMCTS` | 405 | 1184 | **2.92x** | 50 | 58 | **1.17x** |
| `ai.mcts.mlps.MLPSMCTS` | 402 | 1027 | **2.55x** | 35 | 57 | **1.61x** |

`UCTFirstPlayUrgency`, `DownsamplingUCT` and `UCTUnitActions` do not override
`statisticsString()`, so they expose no run counter. Their wall time is capped
at 50 ms on both sides (speedup 0.95-1.05x), which is expected and says nothing
about per-iteration cost.

Interpretation:

- On the small 8x8 map, where per-iteration overhead is relatively large, Rust
  completes roughly **2.5-3.3x** more MCTS iterations in the same budget.
- On the larger melee map, where cloning and simulation dominate each
  iteration, the gain drops to **1.2-1.8x** for the same controllers.
- `InformedNaiveMCTS` gains the most (5-14x). Its Java action comparator does
  much more allocation-heavy work per node, which the Rust port removes.
- These are single-cycle samples and vary appreciably between runs (for example
  `InformedNaiveMCTS` measured 12.4x and 13.8x on 8x8, and 2.5x and 5.3x on
  melee). The direction and order of magnitude are stable; individual ratios
  are not precise.

### Budget-bound controllers

These controllers either terminate before the 50 ms cap (AHTN) or spend the
budget inside their own search (Puppet, IDABCD, MonteCarlo). The table reports
total AI milliseconds over the same 20-cycle match from
[`ai_benchmark_time50.csv`](data/ai_benchmark_time50.csv). When both sides are truly
budget-bound, a time ratio near 1 is expected; it does not mean the Rust search
is not faster.

| Controller | 8x8 Java | 8x8 Rust | 8x8 ratio | Melee Java | Melee Rust | Melee ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ai.ahtn.AHTNAI` | 404.5 | 201.4 | **2.01x** | 1008.9 | 508.2 | **1.99x** |
| `ai.puppet.PuppetNoPlan` | 215.4 | 204.1 | 1.06x | 524.6 | 514.7 | 1.02x |
| `ai.minimax.ABCD.IDABCD` | 198.2 | 200.1 | 0.99x | 517.5 | 504.5 | 1.03x |
| `ai.montecarlo.MonteCarlo` | 200.4 | 200.1 | 1.00x | 553.9 | 509.4 | 1.09x |

AHTN does not consume its full budget on these maps; it finishes the bounded
search early, so the roughly **2x** time reduction reflects genuinely faster
search. Puppet, IDABCD and MonteCarlo use the cap as intended, and their equal
wall times show the budget is being saturated on both sides.

### Stochastic `lib/bots` controllers

These bots were previously called "randomized" because their Java reference
implementations use unseeded `Random` instances inside MCTS/CMAB/SSS search.
Their action streams are therefore not deterministic across runs; the Rust
ports use explicit seeds so seeded runs are reproducible. They are also
time-budgeted: most hard-code a 100 ms inner search, so a 50 ms wall-clock
comparison mostly measures the cap rather than throughput.

Final 50 ms wall time (10 cycles, 8x8, seed `12345`):

| Bot | Java (ms) | Rust (ms) | Ratio |
| --- | ---: | ---: | ---: |
| `GNS.Droplet` | 106.0 | 100.1 | 1.06x |
| `ai.competition.GRojoA3N.GuidedRojoA3N` | 2014.8 | 2000.6 | 1.01x |
| `ai.competition.IzanagiBot.Izanagi` | 210.8 | 200.1 | 1.05x |
| `ai.JZ.MixedBot` | 196.7 | 181.5 | 1.08x |
| `ai.competition.tiamat.Tiamat` | 191.9 | 192.6 | 1.00x |

Droplet's original 0.53x was a benchmark-driver budget bug: Rust was receiving
100 ms instead of the Java-aligned 50 ms. The final matrix above uses the fixed
driver.

To measure actual optimization gain, the three bots with an iteration hook were
run at equal inner search work (500 iterations per decision, 8x8, 5 cycles,
2 repeats, same seed). The fixed-work games ended with the same FINAL result:

| Bot | Pre-optimization Rust | Current Rust | Delta |
| --- | ---: | ---: | ---: |
| `GNS.Droplet` | 51.11 ms | 36.26 ms | **-29.1%** |
| `ai.competition.GRojoA3N.GuidedRojoA3N` | 146.43 ms | 99.06 ms | **-32.4%** |
| `ai.competition.IzanagiBot.Izanagi` | 24.11 ms | 16.66 ms | **-30.9%** |

`MixedBot` and `Tiamat` hard-code 100 ms inner SSS/PGS budgets and do not expose
an iteration budget, so their wall time remains ~1.0x. A fixed-work measurement
would require adding an iteration limit to those loops.

## Optimization pass (post-port)

After the initial Java-vs-Rust measurements, each AI family was optimized
against a fixed Rust-only baseline while preserving Java behavior. These are
same-binary A/B medians, not the final Java-vs-Rust matrix:

| Area | Before | After | Delta |
| --- | ---: | ---: | ---: |
| AHTN fixed 8x8 (100 playouts) | 569.9 ms | 271.6 ms | **-52%** |
| AHTN planner-only 8x8 | 551.3 ms | 229.7 ms | **-58%** |
| AHTN fixed melee | 6761 ms | 4989 ms | **-26%** |
| Puppet 1000 leaves 8x8 | 557.7 ms | 378.8 ms | **-32%** |
| Puppet 1000 leaves melee | 7916 ms | 4943 ms | **-38%** |
| PGSAI fixed 8x8 | 0.44 ms | 0.22 ms | **-50%** |
| PGSAI fixed melee | 45.6 ms | 28.6 ms | **-37%** |
| mayari melee | 11.06 ms | 3.13 ms | **-72%** |
| Coac melee | 3.39 ms | 3.21 ms | -5% |
| Droplet 50 ms | 200.1 ms | 100.1 ms | **-50%** |
| Minimax ABCD 8x8 | 1.84 ms | 1.46 ms | **-21%** |
| Minimax IDABCD 8x8 | 16.67 ms | 13.42 ms | **-20%** |

The environment/core pass also cut engine `step` by **41%**, full matches by
**35-36%**, and partial observation by **67%**. That translated into large AI
gains on melee: Puppet **-52%**, AHTN **-38%**, IDABCD **-58%**, PGSAI **-80%**,
mayari **-33%**. At 50 ms, first-cycle MCTS runs/cycle improved by **18-35% on
8x8** and **111-121% on melee**.

Puppet batch 2 was rejected after measuring flat/slightly negative. Droplet's
2x gap was a benchmark-driver budget-propagation bug, not a search regression.
The remaining budget-saturated bots (`GRojoA3N`, `Izanagi`, `MixedBot`,
`Tiamat`) stay at their hard-coded 100 ms budgets on both sides, so their wall
time is unchanged; the fixed-work table above isolates the real Rust gains for
the three that expose iteration controls.

## Caveats

- Controllers run in mirror matches. This isolates controller cost but means
  games can end early; totals cover however many decisions were actually
  played, which is the same on both sides.
- The Java reference uses unseedable random generators in MCTS and several
  bots. Fixed-computation runs compare cost at equal budgets, not identical
  action streams.
- Java is warmed once per measured match. Longer JIT warmup would reduce Java
  time further and therefore make the reported speedups conservative.
- The 8x8 abstraction totals are around 0.1 ms in Rust. Windows timer precision
  and process scheduling dominate at that scale; use these as
  order-of-magnitude figures.
- The pre-optimization AHTN fixed-budget result (0.91x) was a real regression
  at that setting; after the optimization pass AHTN is 2.13x on 8x8 and 2.35x
  on melee. See the optimization section above.
- `RTMinimax`, `IDRTMinimax` and `ABCD` are measured only on 8x8. Their
  joint-action search does not terminate on the 36-unit melee map at the fixed
  settings (see the melee section); this is a tractability limit of those
  algorithms, not a Rust port failure. The harness now aborts any single
  controller invocation after `-TimeoutSec` (default 300 s) instead of hanging.
- The 50 ms numbers are single-process measurements on a shared desktop, not a
  controlled benchmark rig. Re-run with an idle machine before using them for
  capacity planning.

## Reproduce

From the repository root:

```powershell
# Build Java/Rust drivers and run the fixed-computation 8x8 benchmark.
./rust/scripts/ai_benchmark.ps1 -Mode fixed `
    -Maps @('maps/8x8/basesWorkers8x8.xml') -Cycles 40 -Warmup 1

# Fixed-computation melee benchmark (excludes the unbounded minimax
# controllers; see the tractability note above).
./rust/scripts/ai_benchmark.ps1 -Mode fixed `
    -Maps @('maps/melee14x12Mixed18.xml') -Cycles 40 -Warmup 1 `
    -ExcludeAi @('ai.minimax.RTMiniMax.RTMinimax',
                 'ai.minimax.RTMiniMax.IDRTMinimax',
                 'ai.minimax.ABCD.ABCD')

# 50 ms per-cycle, full-game match (wall-time and budget behavior).
./rust/scripts/ai_benchmark.ps1 -Mode time50 -Cycles 20 -Warmup 1

# 50 ms per-cycle for the stochastic lib/bots controllers.
./rust/scripts/ai_benchmark.ps1 -Mode time50 -Maps @('maps/8x8/basesWorkers8x8.xml') `
    -Ai @('GNS.Droplet', 'ai.competition.GRojoA3N.GuidedRojoA3N',
          'ai.competition.IzanagiBot.Izanagi', 'ai.JZ.MixedBot',
          'ai.competition.tiamat.Tiamat') -Cycles 10 -Warmup 1

# AHTN planner-only isolation (skips the 100-cycle playout).
./rust/scripts/ai_benchmark.ps1 -Mode fixed `
    -Maps @('maps/8x8/basesWorkers8x8.xml') -Ai @('ai.ahtn.AHTNAI') `
    -Cycles 40 -Warmup 1 -AhtnPlayoutLookahead 0

# Fair first-cycle MCTS iteration comparison.
./rust/scripts/ai_benchmark.ps1 -Mode time50 -Cycles 1 -Warmup 1 `
    -Ai @('ai.mcts.uct.UCT', 'ai.mcts.naivemcts.NaiveMCTS',
          'ai.mcts.naivemcts.TwoPhaseNaiveMCTS',
          'ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode',
          'ai.mcts.informedmcts.InformedNaiveMCTS',
          'ai.mcts.believestatemcts.BS1_NaiveMCTS',
          'ai.mcts.believestatemcts.BS2_NaiveMCTS',
          'ai.mcts.believestatemcts.BS3_NaiveMCTS',
          'ai.mcts.mlps.MLPSMCTS')
```

Use `-OutFile <path>` to save the CSV, `-SkipBuild` to reuse existing
binaries, `-Ai`/`-Maps` to narrow a run, `-ExcludeAi` to drop controllers from
the default list, `-TimeoutSec` to change the per-invocation cap (default
300 s), and `-AhtnPlayoutLookahead` to override AHTN's playout horizon
(`0` measures the planner alone). The harness restores all `AI_*` environment
variables when it exits.

## Artifacts

- [`ai_benchmark_fixed_8x8.csv`](data/ai_benchmark_fixed_8x8.csv)
- [`ai_benchmark_fixed_melee.csv`](data/ai_benchmark_fixed_melee.csv)
- [`ai_benchmark_time50.csv`](data/ai_benchmark_time50.csv)
- [`ai_benchmark_time50_first.csv`](data/ai_benchmark_time50_first.csv)
- [`ai_benchmark_time50_bots.csv`](data/ai_benchmark_time50_bots.csv)
- [`ai_benchmark_fixed_8x8_optimized.csv`](data/ai_benchmark_fixed_8x8_optimized.csv)
- [`ai_benchmark_fixed_melee_optimized.csv`](data/ai_benchmark_fixed_melee_optimized.csv)
- [`ai_benchmark_time50_optimized.csv`](data/ai_benchmark_time50_optimized.csv)
- [`ai_benchmark_time50_first_optimized.csv`](data/ai_benchmark_time50_first_optimized.csv)
- [`ai_benchmark_time50_bots_optimized.csv`](data/ai_benchmark_time50_bots_optimized.csv)
