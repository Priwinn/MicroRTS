# AI optimization queue and results

Baseline branch commit: `f5e166d` (Rust-only AI baselines and `ai_opt_bench.ps1`).
Baseline binary snapshot: `rust/target/opt/ai_dump_baseline.exe`.
All timings are Rust-only medians from `rust/scripts/ai_opt_bench.ps1` unless
noted. Builds, tests and benchmarks were run serially by the main agent;
optimizer subagents only analyzed and edited.

## Merged results

| Family | Merged commit(s) | Test status | Measured result |
| --- | --- | --- | --- |
| Environment/core | `447f34a` | full suite + clippy | step -41%, matches -35-36%, partial observation -67%; melee MCTS runs/cycle +111-121%, 8x8 +18-35% |
| AHTN | `079fdf7`, `957da2c` | `ai_ahtn` 8/8 | 8x8 569.9 -> 271.6 ms (-52%); planner-only 551.3 -> 229.7 ms (-58%); melee 6761 -> 4989 ms (-26%); stats/FINAL identical |
| Puppet | `8500300` | `ai_puppet` 7/7 | 8x8 557.7 -> 378.8 ms (-32%); melee 7916 -> 4943 ms (-38%); 50 ms neutral |
| MCTS | `ab25298`, `1d52c0c` | MCTS tests 20/20 | 8x8 mostly 0-5%, MLPS +12%; melee 0-5%; below 10% local bar |
| Minimax | `7c04584`, `ef04b8d`, `87d17a3` | full suite + standard 252/252 | batch 1 ABCD/IDABCD ~-20%; batch 3 ABCD 0.92 -> 0.81 ms (-12%), IDRT -5%, RT/IDABCD flat |
| Stochastic bots | `d4610d2`, `353130a` | all five bot suites + clippy | Droplet 200.1 -> 100.1 ms (-50%); fixed-work gains below |
| Portfolio | `98c0457`, `987cce4` | lib 29 + PGS 10 + LSI 11 + clippy | PGSAI 0.44 -> 0.22 ms 8x8 (-50%); 45.6 -> 28.6 ms melee (-37%) |
| Abstraction/Coac/mayari | `2913c42` | full suite | mayari melee 11.06 -> 3.13 ms (-72%); Coac melee 3.39 -> 3.21 ms (-5%); WorkerRush melee 0.67 -> 0.56 ms (-16%); 8x8 sub-ms/noise |

Puppet batch 2 (`be30f0d`/`5898628`) was rejected: 8x8 -1.9%, melee +2.5%
versus batch 1, within noise and not worth the representation risk.

## Stochastic bots: why the name and fixed-work gains

These bots were previously called "randomized" because their Java reference
implementations use unseeded `Random` instances inside MCTS/CMAB/SSS search.
Their action streams are not deterministic across runs; the Rust ports use
explicit seeds so seeded runs are reproducible. They are also time-budgeted:
most hard-code a 100 ms inner search, so a 50 ms wall-clock comparison mostly
measures the cap, not throughput.

At equal inner search work (500 iterations per decision, 8x8, 5 cycles,
2 repeats, same seed), the fixed-work games ended with the same FINAL result:

| Bot | Pre-optimization Rust | Current Rust | Delta |
| --- | ---: | ---: | ---: |
| `GNS.Droplet` | 51.11 ms | 36.26 ms | -29.1% |
| `ai.competition.GRojoA3N.GuidedRojoA3N` | 146.43 ms | 99.06 ms | -32.4% |
| `ai.competition.IzanagiBot.Izanagi` | 24.11 ms | 16.66 ms | -30.9% |

`MixedBot` and `Tiamat` hard-code 100 ms inner SSS/PGS budgets and do not expose
an iteration budget; their wall time remains ~1.0x. A fixed-work measurement
would require adding an iteration limit to those loops.

## Final evaluation

The merged branch (through minimax batch 3) passed the full release suite,
clippy, and the full standard equivalence gate: **252/252 exact, 0 known gaps,
11m12s**.

Final Java-vs-Rust matrix highlights:

- 8x8: AHTN 2.13x, Puppet 3.74x, RTMinimax 80-129x, IDRT 18.6x, ABCD 26.0x,
  IDABCD 9.9x, PGSAI 37.8x, Coac 52.7x, mayari 29.4x, abstraction 24-42x.
- Melee: AHTN 2.35x, Puppet 1.89x, IDABCD 2.7x, PGSAI 8.4x, Coac 18.4x,
  mayari 37.7x, abstraction 27-34x.
- 50 ms first-cycle MCTS runs/cycle: 3.1-19.0x on 8x8 and 2.7-12.5x on melee.
- Budget-bound AHTN 2.02x; Puppet/IDABCD/MonteCarlo ~1.0-1.1x.
- Stochastic bots 1.00-1.08x wall time; Droplet fixed from 0.53x to 1.06x.

Final CSVs are `docs/ai/performance/data/ai_benchmark_*_optimized.csv`; the consolidated report is
`docs/ai/performance/AI_PERFORMANCE.md`.

## Cross-agent findings

- Puppet: `GameState::get_action_assignment` was linear; `UnitAction::resource_usage`
  allocated each call; `free`/`issue`/`cycle` did linear slot lookups;
  `fill_with_nones` cloned the unit list; `translate_actions` recomputed resource
  usage. Implemented in the environment batch.
- MCTS: `PhysicalGameState::winner/gameover` allocated a `Vec` per cycle;
  `deep_clone` allocated a fresh PGS; `PlayerActionGenerator::new` cloned the PGS
  per expanded node. Implemented in the environment batch.
- Environment now exposes `UnitAction::reservation`, reservation-based
  `ResourceUsage` helpers, `GameState::clone_from`,
  `PhysicalGameState::clone_from`, `assignment_slot_filter`, and an `Arc` PGS in
  `PlayerActionGenerator`.
- AHTN: compact plan snapshots are AHTN-specific; do not copy them to
  Puppet/MCTS without auditing plan consumers.
- Minimax: `PlayerActionGenerator` now has an owned-action path
  (`get_next_action_owned`) used by minimax; existing callers still use the
  clone-retaining path.
- Portfolio: local `execute_action_with_base_usage` mirrors
  `AbstractAction::execute`; keep it in sync if abstraction changes.
