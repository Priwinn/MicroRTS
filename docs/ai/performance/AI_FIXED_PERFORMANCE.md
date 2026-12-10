# Fixed vs faithful AI performance (16x16)

Rust-only comparison of every corrected controller against its faithful
counterpart. Pair names are base names: the faithful column is `<Pair>Java`
and the corrected column is the unsuffixed `<Pair>` (implementation types
still carry the `Fixed` class suffix). Both variants of a pair run the **same
fixed-work settings**, on the same map and seed, in a mirror match (the
controller drives both players).

- Map: `maps/16x16/basesWorkers16x16.xml` (16x16).
- Cycle cap: **4000** (some matches end earlier when a player is eliminated;
  the cycle count actually reached is in the raw CSV).
- Seed: `12345`, action interval 1.
- Metric: sum of the per-action `TIME` lines divided by decisions
  (`ms/decision`). This excludes engine stepping, clone/setup and process
  startup. Ratio = fixed / faithful: below 1.0 means the fixed variant is
  faster.
- Harness: `rust/scripts/ai_fixed_bench.ps1`, one discarded warmup and one
  measured run per variant.
- Raw data: [`ai_fixed_bench_16x16.csv`](data/ai_fixed_bench_16x16.csv) and
  [`ai_fixed_bench_16x16.summary.csv`](data/ai_fixed_bench_16x16.summary.csv).

Differences below roughly 5% are noise on this workload.

## Fixed-work settings

| Family | Setting |
| --- | --- |
| Abstraction, Coac, Mayari | registry defaults (deterministic, no search budget) |
| AHTN | 20 iterations, playout disabled |
| MCTS | 100 iterations, no wall-clock limit |
| Puppet | 100 iterations, 100 plan playouts |
| ABCD | depth 2, 10-cycle playouts |
| IDABCD | 20 iterations |
| IDRTMinimaxRandomized | 20 ms wall-clock (see caveat) |
| Droplet, GuidedRojoA3N, Izanagi | 100 fixed inner iterations |
| MixedBot | 2 ms inner search cap |
| Tiamat | 2 ms inner SSS cap, lookahead 4, 2 playouts |

## Results

| Pair | Faithful ms/dec | Fixed ms/dec | Ratio | Change |
| --- | ---: | ---: | ---: | ---: |
| **Abstraction** | | | | |
| WorkerRush | 0.00159 | 0.00154 | 0.97x | -3.0% |
| LightRush | 0.00205 | 0.00204 | 0.99x | -0.6% |
| HeavyRush | 0.00157 | 0.00158 | 1.01x | +0.9% |
| RangedRush | 0.00116 | 0.00112 | 0.97x | -3.3% |
| WorkerDefense | 0.00193 | 0.00198 | 1.02x | +2.3% |
| LightDefense | 0.00188 | 0.00186 | 0.99x | -0.6% |
| HeavyDefense | 0.00174 | 0.00175 | 1.01x | +0.9% |
| RangedDefense | 0.00128 | 0.00126 | 0.98x | -1.7% |
| WorkerRushPlusPlus | 0.00154 | 0.00153 | 0.99x | -0.6% |
| CRush_V1 | 0.00226 | 0.00212 | 0.94x | -6.2% |
| CRush_V2 | 0.01211 | 0.00812 | **0.67x** | **-32.9%** |
| POWorkerRush | 0.00152 | 0.00158 | 1.04x | +4.1% |
| POLightRush | 0.00207 | 0.00206 | 1.00x | -0.5% |
| POHeavyRush | 0.00157 | 0.00154 | 0.98x | -1.9% |
| PORangedRush | 0.00115 | 0.00114 | 0.99x | -0.9% |
| **AHTN** | | | | |
| AHTNAI | 0.40828 | 0.44912 | 1.10x | +10.0% |
| **MCTS** | | | | |
| UCT | 1.9739 | 1.5769 | **0.80x** | **-20.1%** |
| UCTUnitActions | 0.23799 | 0.23839 | 1.00x | +0.2% |
| BS1_NaiveMCTS | 3.6919 | 3.0992 | **0.84x** | **-16.1%** |
| BS2_NaiveMCTS | 3.69434 | 3.69865 | 1.00x | +0.1% |
| BS3_NaiveMCTS | 3.69536 | 3.08784 | **0.84x** | **-16.4%** |
| MLPSMCTS | 3.33472 | 3.34688 | 1.00x | +0.4% |
| **Puppet** | | | | |
| PuppetNoPlan | 2.53516 | 12.65168 | **4.99x** | **+399%** |
| PuppetSearchAB | 15.7072 | 37.00692 | **2.36x** | **+136%** |
| PuppetSearchMCTS | 16.92616 | 29.19446 | **1.73x** | **+72.5%** |
| **Minimax** | | | | |
| ABCD | 0.01156 | 0.05997 | **5.19x** | **+419%** |
| IDABCD | 0.10637 | 0.45966 | **4.32x** | **+332%** |
| IDRTMinimaxRandomized | 2.86557 | 1.99285 | 0.70x | -30.5% |
| **Bots** | | | | |
| CoacAI | 0.00227 | 0.00236 | 1.04x | +3.8% |
| Mayari | 0.00585 | 0.00574 | 0.98x | -2.0% |
| Droplet | 0.96878 | 0.65517 | **0.68x** | **-32.4%** |
| GuidedRojoA3N | 21.65116 | 21.35328 | 0.99x | -1.4% |
| Izanagi | 37.24285 | 37.24290 | 1.00x | 0.0% |
| MixedBot | 0.00883 | 0.39095 | **44.3x** | **+4329%** |
| Tiamat | 0.01897 | 0.01913 | 1.01x | +0.8% |

## Interpretation

- **Abstraction, Coac, Mayari, Tiamat, GuidedRojoA3N, Izanagi,
  UCTUnitActions, BS2, MLPS, IDABCD-no-cap:** parity within noise. The fixed
  logic adds checks that are negligible next to the game/engine work, and
  Izanagi/Tiamat are dominated by their shared budgeted inner loops.
- **Puppet: 1.7x–5.0x slower.** This is expected and intentional. The fixed
  variants use a fresh flood-fill search instead of Java's per-target cache,
  which can keep stale distances. The cost buys correct pathing on cloned and
  changed states; the faithful controller is faster because it reuses the
  stale cache.
- **ABCD / IDABCD: 4x–5x on this match.** This is dominated by game
  trajectory, not per-node overhead. In a controlled 500-cycle run the fixed
  ABCD was slightly *faster* than faithful (0.0416 vs 0.0476 ms/decision). The
  corrected simultaneous-player bookkeeping leads to longer games with more
  live units and joint actions, and joint-action branching grows
  combinatorially. At 4000 cycles the fixed games issued 3,489 vs 2,771
  actions and 8,000 vs 5,716 decisions.
- **MixedBot: 44x.** The faithful controller is fast because it skips work:
  its first `getBestActionSoFar` returns an empty action and budgets set
  before lazy initialization are ignored. The fixed variant actually runs the
  strategy search. This is a correctness difference, not a performance
  regression in the usual sense.
- **Droplet, CRush_V2, UCT, BS1, BS3 faster.** These differences come from the
  corrected decision/selection logic changing the game trajectory (and, for
  UCT/BS1/BS3, avoiding zero-visit/NaN selection paths). Same iteration
  budget, different states explored; they are not constant-factor speedups of
  identical work.
- **IDRTMinimaxRandomized is not work-comparable.** Faithful silently runs the
  non-randomized search, while the fixed variant runs the advertised
  randomized-root search. The reported 20 ms cap is equal for both; the ratio
  reflects different algorithms, not an implementation speedup.
- **AHTN: +10% per decision, but the fixed game ended at cycle 535 vs 4000.**
  The action streams diverge as soon as corrected evaluation/planner branches
  are reachable, so this is also trajectory-sensitive.

## Reproduction

```powershell
cargo build --release --example ai_dump   # in rust/
powershell -ExecutionPolicy Bypass -File rust/scripts/ai_fixed_bench.ps1 `
  -Cycles 4000 -Warmup 1 -Repeats 1
```

The script accepts `-Filter <regex>` to run a subset (for example
`-Filter 'Puppet|AHTN'`) and `-OutFile` to change the CSV location.
