# AI port status

Branch: `rust-migration/ai-ecosystem`
Base: `rust-migration/unified-core`
Reference: Java `master` (`72f2fd9`)

The AI port is intentionally staged. This page records what is implemented,
what is tested, and what remains. Commit hashes are on the branch.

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

Remaining abstraction variants: `cRush` (`CRanged_Tactic`, `CRush_V1`,
`CRush_V2`, `RangedAttack`), partial-observability variants (`POHeavyRush`,
`POLightRush`, `PORangedRush`, `POWorkerRush`), `WorkerRushPlusPlus`. These are
thin strategy variants over the implemented action layer.

## Step 3: Search, planning and evaluation — core complete, AHTN/puppet open

### Evaluation and rewards — commit `e32c106`

- `SimpleEvaluationFunction`, `SimpleOptEvaluationFunction`,
  `SimpleSqrtEvaluationFunction` 1/2/3, `LanchesterEvaluationFunction`,
  `EvaluationFunctionForwarding`.
- All eight reward functions.

Tests: `tests/ai_evaluation.rs`.

### Minimax — commit `7e620b1`

- `RTMinimax` alpha-beta search with Java-style lookahead semantics.
- Full iterative-deepening/ABCD variants are not yet ported.

Tests: `tests/ai_minimax.rs`.

### MCTS — commit `42faa9b`

- UCT node/selection/expansion/playout/backpropagation.
- `NaiveMCTS` wrapper.
- Budgeted AI interface.

Tests: `tests/ai_mcts.rs`.

### Portfolio, Monte Carlo, stochastic — commit `b9eb961`

- `PortfolioAI` with cross-play evaluation and deterministic/non-deterministic
  strategy handling.
- Flat `MonteCarlo` action sampling.
- `UnitActionProbabilityDistribution`, constant/uniform distributions and the
  distribution-driven AI.

Tests: `tests/ai_search.rs`.

### Still open

- **AHTN**: Lisp domain parser, domain model, predefined operators/predicates,
  and bounded-depth adversarial planner. The Java subsystem is ~25 files and
  should be ported as its own tranche.
- **Puppet**: configurable scripts, transposition/cache tables and
  `PuppetNoPlan`/`PuppetSearchAB`/`PuppetSearchMCTS`. These are wrappers over the
  search/script primitives above.
- MCTS variants: informed, belief-state, MLPS, two-phase, downsampling.
- Minimax variants: ABCD/IDABCD and IDRTMinimax.

## Step 4: Machine learning — core primitives complete

Commit `1c76a05`.

- `TrainingInstance`.
- `FeatureGenerator`, `FeatureGeneratorEmpty`, `FeatureGeneratorSimple`.
- `DiscreteCPD`.
- `NaiveBayes` training/prediction, Laplace smoothing and gain ratio.
- Tests in `tests/ai_machinelearning.rs`.

Remaining ML variants: `FeatureGeneratorComplex`,
`BayesianModelByUnitTypeWithDefaultModel`, `CalibratedNaiveBayes` calibration
loop, `ActionInterdependenceModel`, `FeatureSelection` cross-validation, and XML
model persistence.

## Verification

- `cargo test --release`: 65 tests pass (46 core/unified + 19 AI tests).
- `cargo fmt --check`: pass.
- `cargo clippy --all-targets -- -D warnings`: pass.
- Core differential suite is inherited unchanged from `unified-core`.

## Next tranche

1. Port AHTN domain/parser/planner as one focused subsystem.
2. Port Puppet wrappers on top of `PortfolioAI`/`UCT`.
3. Add the remaining abstraction strategy variants.
4. Add the remaining search/ML variants and model persistence.
