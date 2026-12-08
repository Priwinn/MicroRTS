# Equivalence test modes

The verification suite has three cumulative profiles so a change can be checked
at the appropriate cost. They cover the whole port: engine rules, serialization,
pathfinding, observations and the ported AIs.

| Profile | Intended use | Engine cases | AI cases | Approx. cost |
|---|---|---|---:|---:|---:|
| `fast` | inner loop / pre-commit | 2 maps, 1 UTT, 1 policy, 100 cycles | 1 representative per family, 1 map, 80 cycles | < 1 min |
| `standard` | merge / pre-push | default 12-map matrix, 3 UTTs, 3 policies | all deterministic AIs, 2 maps, 2 seeds, 250 cycles | several minutes |
| `full` | release / branch gate | all 140 maps, 3 UTTs, 3 policies, observations + interop | deterministic + random families, 3 maps, 3 seeds, 500 cycles | long |

Run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File rust/scripts/verify.ps1 -Mode fast
powershell -ExecutionPolicy Bypass -File rust/scripts/verify.ps1 -Mode standard
powershell -ExecutionPolicy Bypass -File rust/scripts/verify.ps1 -Mode full
```

`-NoCore` or `-NoAi` skips one half of a profile. `-SkipBuild` reuses the
existing Java classes and release binaries.

## What each profile checks

### Engine

`differential.ps1` compares Java and Rust state snapshots at a fixed interval.
Fast mode deliberately checks only `basesWorkers8x8` and `melee14x12Mixed18`
with UTT v1/cancel-both, so action generation, production, deaths and state
updates are all exercised without the full map matrix. Standard mode uses the
default 12-map matrix. Full mode runs all 140 maps, observations and
serialization/trace interop.

### AI

`ai_equivalence.ps1` runs the Java AI and the Rust AI from the same map, UTT,
conflict policy, seed and opponent. At each sampled cycle it compares an FNV-1a
hash of the **ordered PlayerAction** returned by the AI; at a coarser interval
it compares a state hash. The Java driver is `rust/tools/java/AiDump.java`; the
Rust driver is `examples/ai_dump.rs`.

Opponents are configurable with `-Opponents`; they are not fixed to PassiveAI.
Fast mode uses `PassiveAI` plus `WorkerRush`; standard mode uses Passive,
WorkerRush and LightRush; full mode adds RangedRush. A mirror match is included
when the tested AI is also an opponent.

### Deterministic search budgets

`AHTNAI`, `PuppetNoPlan` and `PuppetSearchAB` default to wall-clock budgets.
Wall-clock budgets cannot produce the same number of search nodes in a JVM and
in native Rust, so their chosen plans and their simulated effect on the global
unit-ID counter diverge even when the implementations agree. The harness turns
those budgets into fixed playout budgets in both drivers:

- `AI_AHTN_ITERATIONS` (default 100) sets AHTN's playout count and disables its
  time budget.
- `AI_PUPPET_ITERATIONS` (default 1000) sets the per-frame leaf budget and
  disables the frame time budget.
- `AI_PUPPET_PLAN_PLAYOUTS` (default 1000) sets the total plan leaf budget for
  `PuppetSearchAB` and disables its plan time budget.

Pass `-AhtnIterations 0`, `-PuppetIterations 0` or `-PuppetPlanPlayouts 0` to
test the stock wall-clock behavior instead; those runs are smoke comparisons,
not exact ones.

Search AIs also create units inside simulated states, which advances Java's
`Unit.next_ID`/Rust's global counter by an amount that depends on the search.
The drivers snapshot and restore that counter after each `getAction` by default,
so units produced by the real game get the same IDs in both implementations.
Use `-KeepPlanningUnitIds` to compare the raw counter side effects instead.

### Java reference fix: AHTN tokenizer

`ai.ahtn.domain.LispParser.LispTokenizer.nextToken()` called
`currentToken.toString()` when the input ended without a trailing token. A
`StringReader` is always `ready()`, so every `Term.fromString` call and every
shipped domain file threw `NullPointerException` on JDK 21; the AHTN AI could
not be constructed, let alone compared. The reference now returns `null` for
that sentinel, which is the contract its own parser loop already expects. This
is a reference bug fix, not a Rust behavior change.

### Minimax cost controls

Minimax has a much larger branching factor than the abstraction or search AIs.
The harness keeps its cases on the 8x8 map (`-MinimaxMaps`), caps them at 60
cycles (`-MinimaxCycles`), and uses reduced search parameters:

- `RTMinimax`: `-MinimaxLookahead 4`
- `ABCD`: `-MinimaxAbcdDepth 2`, `-MinimaxAbcdPlayout 20`
- `IDABCD`: `-MinimaxIterations 50` with its time budget disabled

Measured worst-case Java action time on `basesWorkers8x8` over 60 cycles:
RTMinimax 18.5 ms, ABCD 10.3 ms, IDABCD 27.1 ms. The Rust side is below 4 ms
in the same runs. All are under the 100 ms per-cycle target.

`IDRTMinimax` ignores Java's iteration budget and is wall-clock driven, so it
remains a known-gap comparison until a fixed-horizon Java mode is available.

Representative fast-mode families:

| Family | Representative |
|---|---|
| Baseline abstraction | `ai.abstraction.WorkerRush` |
| AHTN planning | `ai.ahtn.AHTNAI` |
| Puppet search | `ai.puppet.PuppetNoPlan` |

Standard mode adds the other rush/defense families, `PuppetSearchAB`,
`RTMinimax`, `IDRTMinimax`, `ABCD` and `IDABCD`. Known controller gaps (default
`IDRTMinimax` wall-clock play, and PGSAI's 250-cycle melee search) are reported
as `known_gap_differences` and do not fail the profile. Use `-Strict` to treat
them as failures when checking whether a controller has been finished.

Full mode adds the randomized families (`RandomBiasedAI`, MCTS, portfolio,
Monte Carlo, stochastic, MCTS-backed puppet). They are seeded through Java
reflection on their `Random` fields and through the Rust AI registry, but they
remain **smoke checks** because the Java reference contains unseedable random
sources (see below). Exact mismatches there are reported as smoke differences,
not as hard equivalence failures.

## Java randomness caveats

The Java reference uses several process-global or locally allocated RNGs:

- `util.Sampler.generator` is a static `Random`.
- `rts.PlayerActionGenerator` has a static `Random`, and `getRandom()` creates a
  fresh `new Random()` inside the method.
- `RandomAI` calls `PlayerActionGenerator.getRandom()`, so it cannot be made
  deterministic without changing Java.
- Many AI classes have their own unseeded `Random` fields.
- `PlayerActionGenerator.randomizeOrder()` consumes the static RNG.

The harness seeds every reflectable `Random` field and the known static RNGs.
It marks `RandomAI` and families that use local unseeded randomness as
non-comparable smoke cases. This is a property of the Java source, not a Rust
port failure. If exact randomized-AI parity is required, the Java reference
needs an injectable RNG/deterministic mode; that would be a deliberate change to
the reference, not something the Rust port can infer.

## Console progress

Both differential and AI suites print one line per case:

```text
[17/252] ai.puppet.PuppetNoPlan vs ai.abstraction.WorkerRush melee14x12Mixed18.xml seed=1 ... PASS (4.2s, elapsed 1m12s, eta 4m08s)
```

The summary reports total elapsed and average seconds per case. `verify.ps1`
prints elapsed time for cargo tests, the engine differential and the AI matrix,
plus the total profile time. Progress lines are emitted before each case, so a
slow search AI is visible rather than looking like a stalled suite.

## Sampling and cost controls

`ai_equivalence.ps1` exposes:

- `-Maps`, `-Seeds`, `-Cycles`
- `-ActionInterval`: compare the action stream every N cycles (fast uses 5;
  full uses 1)
- `-StateInterval`: compare state every N cycles (default 50)
- `-Ai`: explicit AI subset
- `-IncludeRandom`: include the randomized families in full mode
- `-SkipBuild`: reuse Java classes and Rust binaries

This lets a failing case be narrowed to one AI/map/seed without rerunning the
full matrix.

## Verification commands

```powershell
# Java/Rust AI action-stream comparison
powershell -ExecutionPolicy Bypass -File rust/scripts/ai_equivalence.ps1 -Mode fast

# Engine-only fast gate
powershell -ExecutionPolicy Bypass -File rust/scripts/differential.ps1 `
  -Maps maps/8x8/basesWorkers8x8.xml maps/melee14x12Mixed18.xml `
  -Versions 1 -Policies 1 -Cycles 100 -Interval 50 -SkipInterop

# Full deterministic AI matrix
powershell -ExecutionPolicy Bypass -File rust/scripts/ai_equivalence.ps1 -Mode full

# Full randomized smoke matrix
powershell -ExecutionPolicy Bypass -File rust/scripts/ai_equivalence.ps1 -Mode full -IncludeRandom
```
