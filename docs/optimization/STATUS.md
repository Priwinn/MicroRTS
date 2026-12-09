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
| Minimax | `7c04584` | full suite + fast equivalence 8/8 | ABCD **1.84 → 1.46 ms (−21%)**, IDABCD **16.67 → 13.42 ms (−20%)**; RT neutral, IDRT +4% noise |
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

## Evaluation resumed

The user lifted the pause on time-sensitive evaluation. The current merged
branch (through minimax batch 2) has passed the full release suite and clippy.
The remaining sequence is:

1. Run the full standard equivalence profile on the merged branch.
2. Run the final combined AI benchmark matrix (fixed 8x8/melee, 50 ms
   first-cycle MCTS, randomized bots) and save the final CSVs.
3. Validate/merge minimax batch 3 when its agent commits, then re-run the
   minimax portion and the standard equivalence gate if core changed.
4. Update `docs/AI_PERFORMANCE.md` and commit the final optimization results.

Minimax batch 3 (shared `PlayerActionGenerator` last-action clone removal) is
in progress in its worktree; no timing is being run against it yet.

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
