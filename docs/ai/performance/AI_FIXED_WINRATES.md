# Fixed vs faithful win rates (16x16, 100 ms)

Head-to-head results for every corrected controller against its faithful
counterpart, using Java’s tournament time-budget convention through the ported
`AIWithComputationBudget` trait. Pair names are base names: faithful is
`<Pair>Java`, corrected is the unsuffixed `<Pair>`.

## Setup

- Map: `maps/16x16/basesWorkers16x16.xml`.
- UTT: version **1** (`VERSION_ORIGINAL`); conflict resolution **1**
  (`MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH`) — the Java defaults.
- Cycle cap: **4000** (matches end earlier when a player is eliminated).
- Time control: **100 ms per `get_action` call**, `ITERATIONS_BUDGET = -1`
  (`AIWithComputationBudget::set_time_budget(100)`). This is the same budget
  Java’s `Tournament.java` applies to budgeted AIs.
- Pairing: 2 seeds (`12345`, `12346`) × both side assignments = **4 games per
  pair**. `PuppetSearchMCTS` appears with 8 games because the MCTS and Puppet
  filter groups both selected it (two independent runs).
- Raw data: [`ai_fixed_winrate_16x16.csv`](data/ai_fixed_winrate_16x16.csv),
  [`ai_fixed_winrate_16x16.summary.csv`](data/ai_fixed_winrate_16x16.summary.csv).
- Harness: `rust/scripts/ai_fixed_winrate.ps1`.

`ABCDJava`/`ABCD` is **not** time-limited: it implements neither
`AIWithComputationBudget` nor `InterruptibleAI`, so a 100 ms cap cannot apply
(the same is true in Java). It was excluded from the 100 ms matrix and run
separately with its bounded depth-2 / 10-cycle-playout setting; that row is
marked `abcd` in the raw data.

A `draw` means the 4000-cycle cap was reached with no winner.

## Results

| Pair | Games | Fixed W-L-D | Fixed win rate | Decisive rate |
| --- | ---: | ---: | ---: | ---: |
| **Abstraction** | | | | |
| CRush_V1 | 4 | 4-0-0 | **100%** | 100% |
| CRush_V2 | 4 | 2-0-2 | **50%** | 100% |
| WorkerRush | 4 | 2-2-0 | 50% | 50% |
| LightRush | 4 | 2-2-0 | 50% | 50% |
| HeavyRush | 4 | 2-2-0 | 50% | 50% |
| RangedRush | 4 | 0-0-4 | 0% | — |
| WorkerDefense | 4 | 2-2-0 | 50% | 50% |
| LightDefense | 4 | 2-2-0 | 50% | 50% |
| HeavyDefense | 4 | 2-2-0 | 50% | 50% |
| RangedDefense | 4 | 0-0-4 | 0% | — |
| WorkerRushPlusPlus | 4 | 2-2-0 | 50% | 50% |
| POWorkerRush | 4 | 2-2-0 | 50% | 50% |
| POLightRush | 4 | 2-2-0 | 50% | 50% |
| POHeavyRush | 4 | 2-2-0 | 50% | 50% |
| PORangedRush | 4 | 0-0-4 | 0% | — |
| **AHTN** | | | | |
| AHTNAI | 4 | 2-2-0 | 50% | 50% |
| **MCTS** | | | | |
| UCT | 4 | 0-0-4 | 0% | — |
| UCTUnitActions | 4 | 3-0-1 | **75%** | 100% |
| BS1_NaiveMCTS | 4 | 1-0-3 | 25% | 100% |
| BS2_NaiveMCTS | 4 | 0-2-2 | 0% | 0% |
| BS3_NaiveMCTS | 4 | 1-1-2 | 25% | 50% |
| MLPSMCTS | 4 | 2-1-1 | 50% | 66.7% |
| **Puppet** | | | | |
| PuppetNoPlan | 4 | 2-2-0 | 50% | 50% |
| PuppetSearchAB | 4 | 3-1-0 | **75%** | 75% |
| PuppetSearchMCTS | 8 | 6-1-1 | **75%** | 85.7% |
| **Minimax** | | | | |
| ABCD (bounded, not 100 ms) | 4 | 0-0-4 | 0% | — |
| IDABCD | 4 | 0-0-4 | 0% | — |
| IDRTMinimaxRandomized | 4 | 0-0-4 | 0% | — |
| **Bots** | | | | |
| CoacAI | 4 | 2-2-0 | 50% | 50% |
| Mayari | 4 | 0-0-4 | 0% | — |
| Droplet | 4 | 3-1-0 | **75%** | 75% |
| GuidedRojoA3N | 4 | 1-1-2 | 25% | 50% |
| Izanagi | 4 | 2-2-0 | 50% | 50% |
| MixedBot | 4 | 1-3-0 | **25%** | 25% |
| Tiamat | 4 | 2-2-0 | 50% | 50% |

## Interpretation

- **Clear fixed advantages:** `CRush_V1` (4–0), `Droplet` (3–1),
  `PuppetSearchAB` (3–1), `PuppetSearchMCTS` (6–1–1 over two runs),
  and `UCTUnitActions` (3–0–1). These fixes change decisions enough to
  matter at this map and budget.
- **Clear faithful advantage:** `MixedBot` lost 1–3 and `BS2_NaiveMCTS`
  lost 0–2–2. Fixing the documented bugs does not guarantee a stronger player;
  some “bugs” were competitively useful, and the fixed variants spend time on
  work the faithful versions skip.
- **Side splits:** most abstraction controllers, AHTN, PuppetNoPlan, Coac,
  Izanagi, and Tiamat split exactly 2–2. On this map the first/second player
  assignment decides those games; there is no measurable strength difference
  at this sample size.
- **All draws:** UCT, the ranged rushes/defenses, Mayari, IDABCD, randomized
  minimax, and bounded ABCD never resolved within 4000 cycles. This is either a
  defensive equilibrium or the 100 ms cap making both sides equally shallow.
- **`ABCD` (corrected) cannot be tested under a 100 ms cap.** Plain `ABCD` is a
  complete depth-4 search with no budget or interruption point; it can take
  minutes per decision on 16x16. The separate bounded run (depth 2, 10-cycle
  playouts) produced four draws.

## Caveats

- Four games per pair is a coarse sample: win rates are quantized to 25%
  steps, and a 2–2 split cannot distinguish strength from side advantage.
- The 100 ms budget is wall-clock; stochastic controllers vary between runs.
  `PuppetSearchMCTS` was run twice by overlapping filters and produced
  3–0–1 in one run and 3–1 in the other.
- The harness sets `AIWithComputationBudget.TIME_BUDGET` directly. Java’s
  tournament can additionally wrap interruptible AIs in `ContinuingAI` to use
  idle cycles; that wrapper is ported but was not enabled here, so idle cycles
  are not spent thinking.
- Unbudgeted controllers (abstraction, Coac, Mayari, plain ABCD) run to
  completion, exactly as they would in Java where no time budget exists.

## Reproduction

```powershell
# build in rust/
cargo build --release --example ai_dump

# all pairs, 100 ms, 2 seeds x both sides
powershell -ExecutionPolicy Bypass -File rust/scripts/ai_fixed_winrate.ps1 `
  -NumSeeds 2 -TimeBudgetMs 100

# plain ABCD cannot honor the budget; run it bounded instead
powershell -ExecutionPolicy Bypass -File rust/scripts/ai_fixed_winrate.ps1 `
  -Filter 'ABCD\.ABCD' -NumSeeds 2 -TimeBudgetMs 0
```
