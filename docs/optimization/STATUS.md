# AI optimization queue and results

Baseline branch commit: `f5e166d` (Rust-only AI baselines and `ai_opt_bench.ps1`).
Baseline binary snapshot: `rust/target/opt/ai_dump_baseline.exe`.
All timings are Rust-only medians from `rust/scripts/ai_opt_bench.ps1` unless
noted. Builds, tests and benchmarks are run serially by the main agent;
optimizer subagents only analyze and edit.

## Concurrency

Four optimizer worktrees were active at a time. The remaining families were
queued so parallel editing could not pollute timing measurements.

## Merged results

| Family | Merged commit(s) | Test status | Measured result |
| --- | --- | --- | --- |
| Environment/core | `447f34a` | full suite + clippy | step **−41%**, matches **−35–36%**, partial observation **−67%**; melee MCTS runs/cycle **+111–121%**, 8x8 **+18–35%** |
| AHTN | `079fdf7`, `957da2c` | `ai_ahtn` 8/8 | 8x8 **569.9 → 271.6 ms (−52%)**; planner-only **551.3 → 229.7 ms (−58%)**; melee **6761 → 4989 ms (−26%)**; stats/FINAL identical |
| Puppet | `8500300` | `ai_puppet` 7/7 | 8x8 **557.7 → 378.8 ms (−32%)**; melee **7916 → 4943 ms (−38%)**; 50 ms neutral |
| MCTS | `ab25298`, `1d52c0c` | MCTS tests 20/20 | 8x8 mostly 0–5%, MLPS +12%; melee 0–5%; below 10% local bar |
| Minimax | `7c04584`, `ef04b8d`, `87d17a3` | full suite + standard 252/252 | batch 1 ABCD/IDABCD ≈−20%; batch 3 ABCD **0.92 → 0.81 ms (−12%)**, IDRT −5%, RT/IDABCD flat |
| Randomized bots | `d4610d2`, `353130a` | all five bot suites + clippy | Droplet **200.1 → 100.1 ms (−50%)**; GRojo/Izanagi/Mixed/Tiamat flat (budget-bound) |
| Portfolio | `98c0457`, `987cce4` | lib 29 + PGS 10 + LSI 11 + clippy | PGSAI **0.44 → 0.22 ms 8x8 (−50%)**; **45.6 → 28.6 ms melee (−37%)** |
| Abstraction/Coac/mayari | `2913c42` | full suite | mayari melee **11.06 → 3.13 ms (−72%)**; Coac melee 3.39 → 3.21 ms (−5%); WorkerRush melee 0.67 → 0.56 ms (−16%); 8x8 sub-ms/noise |

Puppet batch 2 (`be30f0d`/`5898628`) was rejected: 8x8 −1.9%, melee +2.5%
versus batch 1, within noise and not worth the representation risk.

Minimax batch 2 is committed on branch `ai-opt-minimax-b2` as `af9fae0` but is
**not merged or validated**. It adds scratch playout state via
`GameState::clone_from`, reservation-based action translation, and greedy-scan
clone removal; expected additional ABCD/IDABCD gain is 6–15%. Validation,
equivalence and timing are paused with the rest of the evaluation queue.

## Environment effect on AI workloads

Fixed 8x8: Puppet **−29%**, IDABCD **−41%**, PGSAI −9%, Coac −12%, mayari −9%,
AHTN −1.5%. Fixed melee: Puppet **−52%**, AHTN **−38%**, IDABCD **−58%**,
PGSAI **−80%**, Coac −8%, mayari **−33%**.

## Final evaluation

The merged branch (through minimax batch 3) passed the full release suite,
clippy, and the full standard equivalence gate: **252/252 exact, 0 known gaps,
11m12s**.

The final Java-vs-Rust matrix is complete. Key 8x8 speedups: AHTN **2.13x**,
Puppet **3.74x**, RTMinimax **80–129x**, IDRT **18.6x**, ABCD **26.0x**,
IDABCD **9.9x**, PGSAI **37.8x**, Coac **52.7x**, mayari **29.4x**, abstraction
**24–42x**. Melee: AHTN **2.35x**, Puppet **1.89x**, IDABCD **2.7x**, PGSAI
**8.4x**, Coac **18.4x**, mayari **37.7x**, abstraction **27–34x**.

At 50 ms, first-cycle MCTS runs/cycle are **3.1–19.0x** on 8x8 and
**2.7–12.5x** on melee. Budget-bound AHTN is **2.02x**; Puppet/IDABCD/
MonteCarlo are ~1.0–1.1x. The randomized bots are 1.00–1.08x, with Droplet
fixed from 0.53x to 1.06x.

Final CSVs are the `docs/ai_benchmark_*_optimized.csv` files; the consolidated
report is `docs/AI_PERFORMANCE.md`.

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
  `PlayerActionGenerator`. AI agents were told to adopt these locally.
- AHTN: compact plan snapshots are AHTN-specific; do not copy them to
  Puppet/MCTS without auditing plan consumers.
- Minimax: the remaining `PlayerActionGenerator::get_last_action` clone is the
  biggest shared minimax lever; the environment agent handed the core half to
  the minimax agent.
