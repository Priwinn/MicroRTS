# `lib/bots` port plan

The seven bundled competition bots are ported from their public source
repositories where available. The local jar is the behavioral authority; the
repository is used for readable source, and `javap`/decompilation resolves any
source-vs-jar difference.

## Inventory

| Bot | Jar | Main class | Public source | Type | Worktree/branch |
|---|---|---|---|---|---|
| Coac | `Coac.jar` | `ai.coac.CoacAI` | `Coac/coac-ai-microrts` | deterministic rule-based | `ai-bot-coac` |
| Droplet | `Droplet.jar` | `GNS.Droplet` | `zuozhiyang/Droplet` | randomized GNS MCTS | `ai-bot-droplet` |
| GRojoA3N | `GRojoA3N.jar` | `ai.competition.GRojoA3N.GuidedRojoA3N` | `rubensolv/GRojoA3N` | randomized CMAB/scripts | `ai-bot-grojoa3n` |
| Izanagi | `Izanagi.jar` | `ai.competition.IzanagiBot.Izanagi` | `rubensolv/IzanagiBot` | randomized CMAB/scripts | `ai-bot-izanagi` |
| mayariBot | `mayariBot.jar` | `mayariBot.mayari` | `barvazkrav/mayariBot` | deterministic rule-based | `ai-bot-mayari` |
| MixedBot | `MixedBot.jar` | `ai.JZ.MixedBot` | `AmoyZhp/MixedBotmRTS` | randomized hybrid | `ai-bot-mixedbot` |
| Tiamat | `TiamatBot.jar` | `ai.competition.tiamat.Tiamat` | `jr9Hernandez/TiamatBot` | randomized SSS/CMAB | `ai-bot-tiamat` |

MixedBot also integrates Tiamat, Capivara (`rubensolv/CapivaraBot`) and
StrategyTactics (`nbarriga/microRTSbot`); its porter clones all three for
reference.

## Per-bot process

1. Clone the public source into a temporary reference directory outside the
   Rust worktree and record the commit.
2. Compare the source tree with the bundled jar. If classes/behavior differ,
   decompile the jar (`javap -c`, CFR/Procyon) and treat the jar as canonical.
3. Port only the AI-specific logic into
   `rust/crates/microrts/src/ai/bots/<bot>/`, reusing the existing Rust core,
   abstraction layer, pathfinders, MCTS and script infrastructure where the
   behavior matches.
4. Add minimal registry entries in `ai.rs` for the Java class name and a short
   name.
5. Preserve Java bugs and ordering quirks; document them at the point of
   reproduction.
6. Add `tests/ai_bot_<bot>.rs`: construction, clone/reset, legal actions,
   deterministic first actions/gameplay, and seeded smoke games for randomized
   bots.
7. Commit on the bot's own branch; never merge other bot branches.

## Java reference testing

The local jar can be loaded by the existing Java `AiDump`:

```powershell
java -cp "rust/target/java-classes;lib/*;lib/bots/Coac.jar" `
  AiDump maps/8x8/basesWorkers8x8.xml 1 1 12345 200 5 50 `
  ai.coac.CoacAI ai.PassiveAI
```

The Rust driver is the normal `ai_dump` binary. Deterministic bots (Coac,
mayari) must match the exact ordered action/state stream. Randomized bots
(Droplet, GRojoA3N, Izanagi, MixedBot, Tiamat) are compared with seeded smoke
games and structural assertions because the Java sources use unseeded RNGs.

If a jar bundles old `ai`/`rts` classes that shadow the current core, the porter
must document the classpath order and use only the bot classes from the jar.

## Shared infrastructure

Several bots share generations of the same frameworks:

- configurable scripts / expanded choice points (Izanagi, MixedBot, Tiamat)
- CMAB/A3N and asymmetric unit managers (GRojoA3N, Izanagi, Tiamat)
- script-guided MCTS (Droplet)
- wait-1 abstraction behavior (Coac)

Porters may implement these locally to keep their branch self-contained. At
integration, duplicated support is extracted into shared `ai/bots/common`
modules and all bot branches are re-tested against the same reference jars.

## Integration order

1. Coac and mayari — deterministic, establish the bot registry/test pattern.
2. Tiamat — core SSS/scripts stack.
3. Droplet — script-guided MCTS.
4. GRojoA3N and Izanagi — CMAB/asymmetric scripts, reusing Tiamat/common work.
5. MixedBot — depends on Tiamat, Capivara and StrategyTactics; integrate last.

Each branch is merged into an integration worktree one at a time. Expected
conflicts are `ai.rs`, shared bot modules and any minimal core hooks; those are
resolved centrally and followed by a full `cargo test`, clippy/fmt and
`verify.ps1 -Mode fast/standard` run.

## Risks

- The jars may target older microRTS commits; source APIs can differ from the
  current Rust core.
- Some repositories have no explicit license; attribution and source commit are
  recorded in the bot module docs.
- Bundled engine classes can shadow current classes on the Java classpath.
- Randomized bots cannot be bit-compared without a Java-side deterministic RNG.
- Seven concurrent builds are resource-heavy; per-bot tests should be scoped
  until integration.

## Status

All seven bots are ported and merged into the main AI branch.

| Bot | Commit | Bot tests | Notes |
|---|---|---:|---|
| Tiamat | `71c47db` | 12 | Exact short smoke on 8x8, 9x8, 16x16, 24x24, 32x32 |
| Droplet | `fd0c0f7` | 15 | Exact cycle-0 hashes; randomized search afterwards |
| mayariBot | `12911f7` | 7 | Exact 12/12/24-case matrices; shuffle-limited maps |
| Coac | `a142bca` | 8 | Exact full games until Java’s own random fallback |
| GRojoA3N | `95f4d96` | 10 | `Rojo` script streams exact on eight map/script selections |
| Izanagi | `2bda19d` | 8 | CMAB/SSS structural parity; randomized search |
| MixedBot | `cde9d56` | 8 | Exact 8x8 100-cycle and short multi-map protocols |

Bot smoke matrix (9 registered classes vs PassiveAI, 8x8, 20 cycles):

```text
cases=9 exact_failures=0
7 SMOKE-PASS
2 expected SMOKE differences (GNS.Droplet, ai.CMAB.GuidedA3NW)
RESULT: PASS
```

The Java harness classpath includes `lib/bots/*`; MixedBot needs the
GRojoA3N jar for `ai.CMAB` and asymmetric manager classes.

A follow-up centralization workstream extracted the shared bot infrastructure:

- `bots/common/manager.rs` — `ManagerClosestEnemy` and manager lookup
- `bots/common/script.rs` + `behavior.rs` — configurable scripts and behaviors
- `bots/common/strat.rs` — `AdaptableStratType`/state
- `bots/common/unit_script.rs` — generic `UnitScriptData<T>`
- `bots/common/cmab.rs` — asymmetric CMAB node/generator/table entry

MixedBot, Tiamat, Izanagi and GRojoA3N now use the shared modules. Tiamat’s
port-only `reduced[299]` override, the two defense-radius variants and the two
CMAB behavior variants are explicit compatibility switches. The SSS/PGS
controllers remain bot-local because they are genuinely different Java classes,
as do `ReducedGameState` and GRojoA3N’s chromosome/GP script interpreter.

All 68 bot tests and the full crate suite pass after centralization; the change
is a net reduction of roughly 2.8k lines.

Corrected variants for Izanagi, MixedBot and Tiamat use the unsuffixed
`Izanagi`, `MixedBot` and `Tiamat` registry names; their implementation types
and scoped aliases retain the `Fixed` class names
(`ai.fixed.izanagi.IzanagiFixed`, `ai.fixed.mixedbot.MixedBotFixed`,
`ai.fixed.tiamat.TiamatFixed`). The faithful ports are `IzanagiJava`,
`MixedBotJava` and `TiamatJava`. See
`docs/ai/correctness/JAVA_QUIRK_CORRECTIONS.md` for the issue catalog and
behavior changes.
