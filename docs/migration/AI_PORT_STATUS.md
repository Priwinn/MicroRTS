# AI port status

Branch: `rust-migration/ai-ecosystem`
Base: `rust-migration/unified-core`
Reference: Java `master` (`72f2fd9`)

The AI port is intentionally staged. This page records what is implemented,
what is tested, and what remains. Commit hashes are on the branch.

## Corrected variants

Faithful controllers use the `<Name>Java` registry name and corrected
controllers use the unsuffixed `<Name>`. Documented Java bugs are corrected
only in the unsuffixed variants (`AHTNAI`, `UCT`, `PuppetNoPlan`, `CoacAI`,
...); their implementation types and scoped aliases retain the `Fixed` class
names under `ai.fixed.<family>.<Name>Fixed`. Corrected variants intentionally
produce different action streams and are excluded from the Java-exact
equivalence matrix. Classification, corrected behavior, and per-family flags:
`docs/ai/correctness/JAVA_QUIRK_CORRECTIONS.md`.

## Step 1: AI core contract — complete

Commit `4b4f9f2`.

- `ParameterSpecification`, `ParameterType`, `ParameterValue`.
- Extended `AI`: `reset(UnitTypeTable)`, `get_parameters`, statistics,
  pre-game analysis with a folder, clone semantics.
- `AIWithComputationBudget`, `InterruptibleAI`, `ContinuingAI`,
  `PseudoContinuingAI`.
- `RandomBiasedSingleUnitAI`.
- Controller registry via `make_ai` / `make_ai_with_utt`, handling Java class
  names and short names.

Tests: `tests/ai_core.rs`.

## Step 2: Abstraction and pathfinding — complete for the standard families

### Pathfinders — commit `5da29ca`

- A* (existing), BFS (existing), FloodFill, Greedy, OldAStar alias.
- Java A* fixture retained; all variants tested on the corridor map.

### Abstraction layer — commit `5564fec`

- `Move`, `Train`, `Build`, `Harvest`, `Attack`, `Idle`.
- `AbstractionLayerAI` with stable-slot action map, `translate_actions`,
  building-position search and pathfinder injection.

Tests: `tests/ai_abstraction.rs`.

### Strategies — commits `534a4b5`, `18d2a33`

Implemented:

- `WorkerRush`, `LightRush`, `HeavyRush`, `RangedRush`.
- `WorkerDefense`, `LightDefense`, `HeavyDefense`, `RangedDefense`.
- `EconomyRush`, `SimpleEconomyRush`, `EconomyMilitaryRush`,
  `EconomyRushBurster`, `EMRDeterministico`.
- Headless `WorkerRush` vs `PassiveAI` match.

Tests: `tests/ai_strategies.rs`.

Abstraction variants — complete:

- `WorkerRushPlusPlus`.
- `cRush`: `CRush_V1`, `CRush_V2`, `CRanged_Tactic`, `RangedAttack`.
- Partial observability: `POWorkerRush`, `POLightRush`, `POHeavyRush`,
  `PORangedRush`.
- Rushes and defenses now share verbatim Java `RushBase`/`DefenseBase` paths;
  the earlier configurable approximation was removed.
- Exact harness matrix: 96/96 for the eight rush/defense controllers
  (2 maps, 2 seeds, 3 opponents, 250 cycles); 32/32 for PO vs exact rushes in
  partial mode.

Tests: `tests/ai_abstraction_variants.rs`, `tests/ai_strategies.rs`.

## Step 3: Search, planning and evaluation — complete

### Evaluation and rewards — commit `e32c106`

- `SimpleEvaluationFunction`, `SimpleOptEvaluationFunction`,
  `SimpleSqrtEvaluationFunction` 1/2/3, `LanchesterEvaluationFunction`,
  `EvaluationFunctionForwarding`.
- All eight reward functions.

Tests: `tests/ai_evaluation.rs`.

### Minimax — full family

- `RTMinimax`, `RTMiniMaxNode`, `RTMiniMaxRandomizedRootNode`.
- `IDRTMinimax` and `IDRTMinimaxRandomized` with the explicit iterative-
  deepening stack.
- `ABCD`/`ABCDNode` with duration-aware alpha-beta and WorkerRush playouts.
- `IDABCD` with randomly ordered action generators.
- Java-compatible integer-HP evaluation; the randomized variant reproduces
  Java’s unused randomized search path during play.
- Exact equivalence: `RTMinimax`/`ABCD` 80 cycles; `IDABCD` with a fixed
  iteration budget; `IDRTMinimax` with a fixed search horizon. Stock
  `IDRTMinimax` play is wall-clock driven; the harness uses horizon 16 for exact
  streams and keeps stock timing as an optional smoke mode.
- Harness cost bounds: 8x8 only, 60-cycle cap, lookahead 4, ABCD depth 2 /
  playout 20, IDABCD 50 iterations. Measured Java worst case is 27 ms/action.

Tests: `tests/ai_minimax.rs`.

### MCTS — full family

- `UCT`, `UCTFirstPlayUrgency`, `DownsamplingUCT`, `UCTUnitActions` and their
  nodes.
- `NaiveMCTS`, `NaiveMCTSNode`, unit-action tables, `TwoPhaseNaiveMCTS`,
  `TwoPhaseNaiveMCTSPerNode`.
- `InformedNaiveMCTS` with informed priors.
- `BS1`/`BS2`/`BS3` believe-state variants and `AIWithBelieveState`.
- `MLPSMCTS`/`MLPSNode`.
- Shared `MCTSNode`, exact `BigUint` joint-action keys and Java long codes.
- Java quirks preserved: UCT’s budget+1 playout, reversed exploration formulas,
  Downsampling duplicates, NaiveMCTS clone/strategy loss, MLPS sampling,
  BS1–BS3 reset/belief bugs.
- Corrected variants exist separately: `UCT`, `UCTUnitActions`,
  `BS1_NaiveMCTS`, `BS2_NaiveMCTS`, `BS3_NaiveMCTS`, `MLPSMCTS`. They are
  registered under the unsuffixed short name and
  `ai.fixed.mcts.<Name>Fixed`; the faithful ports are `UCTJava`,
  `UCTUnitActionsJava`, `BS1_NaiveMCTSJava`, `BS2_NaiveMCTSJava`,
  `BS3_NaiveMCTSJava` and `MLPSMCTSJava`. Corrected variants are not part of
  the Java-exact matrix. See `docs/ai/correctness/JAVA_QUIRK_CORRECTIONS.md`.
- Randomized variants are checked with structural tests and seeded smoke
  games; Java’s shared unseedable RNG prevents exact action-stream parity.

Tests: `tests/ai_mcts_variants.rs`, `tests/ai_mcts.rs`,
`tests/ai_mcts_fixed.rs`.

### Portfolio, Monte Carlo, stochastic

- `PortfolioAI` with cross-play evaluation and deterministic/non-deterministic
  strategy handling.
- `PGSAI`, `UnitScriptsAI` and the full `UnitScript*` family. Exact with fixed
  iterations/lookahead on both maps and all three opponents, 250 cycles; the
  playout evaluator now uses Java's integer hit-point division.
- `LSI` Monte Carlo search and `Sampling`, including estimator, reuse,
  generation, evaluation, relaxation, epoch and halving modes.
- Flat `MonteCarlo` action sampling.
- `UnitActionProbabilityDistribution`, constant/uniform distributions and the
  distribution-driven AI.

Tests: `tests/ai_search.rs`, `tests/ai_portfolio_greedy.rs`,
`tests/ai_montecarlo_lsi.rs`.

### AHTN and Puppet — faithful ports

- **AHTN** (`ai/ahtn.rs`, `ai/ahtn/`): full `ai.ahtn` port, split into
  `lisp`, `symbol`, `term`, `domain`, `predefined` and `planner` modules.
  - Lisp tokenizer/parser with line and block comments and one-character
    pushback.
  - `Parameter`, `Variable`, `Binding`, `Term`, `Function`, clauses and the
    stateful first/next-match enumeration.
  - `HtnOperator`, `HtnMethod`, `MethodDecomposition` with Java object
    identity, cloning and variable renaming.
  - All predefined predicates/functions/operators, including A* pathfinding
    and resource usage.
  - `AdversarialBoundedDepthPlannerAlphaBeta`: alpha-beta, iterative
    deepening, playout evaluation, binding trail/restore semantics,
    `AdversarialChoicePoint`, execution-cycle handling and statistics.
  - `AHTNAI` with the Java defaults (flexible single-target portfolio domain,
    100 ms, -1 iterations, 100-cycle playout lookahead,
    `SimpleSqrtEvaluationFunction3`, `WorkerRush` playout policy).
  - The planner's cycle-0 max/min operator lists match Java on
    `basesWorkers8x8`. Under a fixed 100-playout budget the full standard
    matrix (2 maps, 2 seeds, three opponents) matches Java exactly at 250
    cycles, including the cycle-190 WorkerRush playout regression.
  - A Java-faithful integer-HP evaluation is used for playouts
    (`SimpleSqrtEvaluationFunction3` divides `int` hit points before `sqrt`).
  - Java quirks reproduced and documented: `can-produce` parameter lookup,
    `direction` first-match behavior, `!wait` `updatedTermCycle == -1`, binding
    prepending/rollback semantics, and `next-available-unit` including `?_`.
  - The reference `LispTokenizer` NPE at EOF was fixed in the Java tree so the
    stock AHTN AI can load its shipped domains on JDK 21.
- **Puppet** (`ai/puppet.rs`): full `ai.puppet` port.
  - `ConfigurableScript`, `Options`, exact mixed-radix choice-combination
    enumeration, `SingleChoiceConfigurableScript`, `BasicConfigurableScript`.
  - `PuppetBase`, `Move`/`MoveGenerator`, `PuppetNoPlan`.
  - `PuppetSearchAB` with the explicit ABCD stack, alpha/beta propagation,
    transposition/cache tables, iterative deepening, plan updates and
    statistics.
  - `PuppetSearchMCTS`/`PuppetMCTSNode` with UCT selection/expansion/update,
    simulation policies and plans.
  - `PuppetGameState`, `CacheTable`, `TranspositionTable`, Zobrist hashing.
  - Java bugs preserved/documented: choice-point position vs enum ordinal,
    Light default before Worker, inconsistent free-resource definitions,
    expansion reservations, stale frame budgets, plan setters not recomputing
    `PLAN`, alpha/beta ordering, broken clones, zero-division statistics.
  - Deterministic equivalence uses fixed leaf budgets. `PuppetNoPlan` and
    `PuppetSearchAB` match Java exactly on the full standard matrix (2 maps,
    2 seeds, three opponents, 250 cycles).
  - Java `AbstractionLayerAI` keys actions by `Unit` identity and `FloodFill`
    caches stale distances; both quirks affect Puppet on cloned/melee states
    and are reproduced locally in `puppet.rs` without changing shared code.
  - Tests: `tests/ai_puppet.rs` (7 tests, including the two-worker cycle-50
    regression).


## Step 4: Machine learning — complete

- `TrainingInstance`.
- `FeatureGenerator`, `FeatureGeneratorEmpty`, `FeatureGeneratorSimple`,
  `FeatureGeneratorComplex`.
- `DiscreteCPD` with XML persistence.
- `BayesianModel`, `NaiveBayes`, `CalibratedNaiveBayes` with smoothing,
  calibration, gain-ratio selection and cross-validation.
- `ActionInterdependenceModel` with action/type interdependence statistics and
  persistence.
- `BayesianModelByUnitTypeWithDefaultModel`, `FeatureSelection`.
- Java quirks preserved and documented: invalid `CalibratedNaiveBayes` closing
  tag, swapped CPD dimensions, additive training, untrained clone semantics,
  broken cross-validation reduction, calibration shuffle/index mismatch, and
  `System.exit` paths surfaced as errors.
- Tests: `tests/ai_machinelearning.rs`, including Java-golden XML/models.

Remaining ML plumbing: `FeatureGenerator.loadTraces`/ARFF helpers, which depend
on trace/zip infrastructure outside the model family.

## External competition bots (`lib/bots`)

All seven bundled bots are ported under `src/ai/bots/`:

- Coac (`ai.coac.CoacAI`)
- Droplet (`GNS.Droplet`)
- GRojoA3N (`ai.competition.GRojoA3N.GuidedRojoA3N`, `Rojo`,
  `GuidedA3NW`)
- Izanagi (`ai.competition.IzanagiBot.Izanagi`)
- mayariBot (`mayariBot.mayari`)
- MixedBot (`ai.JZ.MixedBot`)
- Tiamat (`ai.competition.tiamat.Tiamat`)

The ports preserve each bot's source/jar quirks, use the existing abstraction,
MCTS, evaluation and script infrastructure where behavior matches, and have
per-bot tests (`tests/ai_bot_*.rs`). Deterministic bots are compared exactly
with the jar; randomized/time-budgeted bots are seeded structural and smoke
checks. `lib/bots/*` is included in the Java equivalence classpath.

Shared bot infrastructure (managers, configurable scripts/behaviors,
adaptable-strategy state, unit-script data and asymmetric CMAB nodes) lives in
`src/ai/bots/common/`; the SSS/PGS controllers remain bot-local because the Java
classes are different. See `docs/migration/BOTS_PORT_PLAN.md` for source commits,
dependency maps, deviations and the bot smoke matrix.

## Verification

- `cargo test --release`: all test binaries pass, including the new
  abstraction, minimax, MCTS, portfolio/LSI and ML suites.
- `cargo fmt --check`: pass.
- `cargo clippy --all-targets -- -D warnings`: pass.
- Core engine differential: pass (108 standard cases; 1260 full cases).
- AI equivalence: exact action/state hashes for deterministic families;
  randomized families are seeded smoke checks. The standard profile is
  **252/252 exact** in 15m44s (engine 42.7s, AI 13m20s).

Run `rust/scripts/verify.ps1 -Mode fast|standard|full` for the tiered
whole-port gates. Per-case progress, elapsed time and ETA are printed.

AI-vs-Java controller speedups and 50 ms scaling measurements are in
[`AI_PERFORMANCE.md`](../ai/performance/AI_PERFORMANCE.md). The harness is
`rust/scripts/ai_benchmark.ps1`; raw results are the `ai_benchmark_*.csv` files.

## Remaining outside the non-DSL scope

1. Synthesis/DSL and GUI/socket/JNI/tournament integration (explicitly
   excluded from these steps).
2. `FeatureGenerator.loadTraces`/ARFF helpers, which need trace/zip plumbing.
3. Exact action-stream parity for AIs whose Java reference uses unseedable
   RNGs, and a fixed-horizon Java mode for default `IDRTMinimax`.

All non-DSL controller families are ported: abstraction/rush/defense/PO, AHTN,
Puppet, minimax, MCTS, portfolio/PGS, LSI/Monte Carlo, stochastic and the
Bayesian ML models.
