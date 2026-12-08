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

Representative fast-mode families:

| Family | Representative |
|---|---|
| Baseline abstraction | `ai.abstraction.WorkerRush` |
| Minimax/search | `ai.minimax.ABCD.ABCD` |
| AHTN | `ai.ahtn.AHTNAI` |
| Puppet | `ai.puppet.PuppetNoPlan` |

Standard mode adds the standard rush, defense, economy families, `RTMinimax`,
`IDRTMinimax`, `IDABCD` and `PuppetSearchAB`.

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
