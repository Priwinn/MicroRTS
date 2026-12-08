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

## Step 3: Search, planning and evaluation — complete, with documented simplifications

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

### AHTN and Puppet — implemented, with documented simplifications

- **AHTN** (`ai/ahtn.rs`): Lisp tokenizer/parser, terms, variables, bindings,
  clauses, operators, methods, domain loader, predefined predicates/operators,
  and a depth-first method-decomposition planner. It loads the shipped
  `data/ahtn/*.lisp` domains and plans against them. The Java adversarial
  bounded-depth planner is approximated by deterministic first-success
  decomposition search rather than alpha-beta over both players.
- **Puppet** (`ai/puppet.rs`): configurable script trait, single-choice script,
  basic script, `PuppetNoPlan`, `PuppetSearchAB` (one-ply choice evaluation) and
  `PuppetSearchMCTS` (UCT-backed). The full Java choice-point tree and
  transposition/cache tables are not reproduced.
- **MCTS variants**: `TwoPhaseNaiveMCTS`, `InformedNaiveMCTS`, `BS1/2/3`,
  `MLPSMCTS`, `DownsamplingUCT`, `UCTUnitActions`, `UCTFirstPlayUrgency` are
  ported as thin wrappers over the UCT core.
- **Minimax variants**: `IDRTMinimax`, `ABCD`, `IDABCD`,
  `RTMinimaxRandomized` are ported as wrappers over `RTMinimax`.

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

- `cargo test --release`: 70 tests pass (46 core/unified + 24 AI tests).
- `cargo fmt --check`: pass.
- `cargo clippy --all-targets -- -D warnings`: pass.
- Core differential suite is inherited unchanged from `unified-core`.

AHTN, Puppet and the search variants landed in commit `d6399aa`.

## Remaining outside step 3

Step 3 is complete for the ported controller families. The remaining work is in
other tranches:

1. `cRush` and partial-observability abstraction variants.
2. ML model persistence/calibration and the remaining model wrappers.
3. Exact Java parity for the AHTN adversarial planner and Puppet choice-point
   tree if bit-level controller behavior is required.
4. Synthesis/DSL and integration work (explicitly excluded from these steps).
