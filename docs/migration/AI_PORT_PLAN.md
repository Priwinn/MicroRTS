# AI ecosystem port plan

Branch: `rust-migration/ai-ecosystem`, based on `rust-migration/unified-core`.
This branch implements the recommended AI porting steps 1-4, excluding the
synthesis/DSL tree (step 5) and the integration/GUI/tournament work (step 6).

The simulation core is already Java-parity tested. AI ports do not need to be
RNG-identical to Java: the Java AIs use unseeded random streams in several
places. The acceptance target is strategic compatibility, deterministic behavior
where a seed is supplied, and the same public controller contract.

## Step 1: AI core contract

- Extend `AI` with:
  - `reset(UnitTypeTable)`
  - `get_parameters()`
  - `statistics_string()` / `print_stats()`
  - `pre_game_analysis(..., read_write_folder)`
  - Java-compatible clone semantics via `clone_box`
- Add `ParameterSpecification` and `ParameterValue` types.
- Add `AIWithComputationBudget` (time and iteration budgets).
- Add `InterruptibleAI`, `ContinuingAI`, and `PseudoContinuingAI` wrappers.
- Keep `RandomAI`, `RandomBiasedAI`, `PassiveAI`, and add
  `RandomBiasedSingleUnitAI`.
- Add a name/parameter-driven AI registry so `GameSettings` can load every
  ported controller by Java class name or short name.

## Step 2: abstraction layer and pathfinding

### 2a. Pathfinding variants

- Keep A* and BFS.
- Add `FloodFillPathFinder`, `GreedyPathFinder`, and `OldAStarPathFinder`.
- Reuse the Java A* tie-break fixture where applicable.

### 2b. Abstract action layer

- Port `AbstractAction`, `Move`, `Train`, `Build`, `Harvest`, `Attack`, `Idle`.
- Port `AbstractionLayerAI`:
  - abstract action map keyed by stable unit slot
  - `translateActions`
  - `findBuildingPosition`
  - `buildIfNotAlreadyBuilding`
  - pathfinder injection.

### 2c. Strategy AIs

Port the standard abstraction strategies in this order:

1. `WorkerRush`
2. `LightRush`
3. `HeavyRush`
4. `RangedRush`
5. `WorkerDefense`, `LightDefense`, `HeavyDefense`, `RangedDefense`
6. `EconomyRush`, `EconomyMilitaryRush`, `SimpleEconomyRush`,
   `EconomyRushBurster`, `EMRDeterministico`, `WorkerRushPlusPlus`
7. `cRush` variants and partial-observability variants.

Each strategy gets a seeded constructor where randomness is used.

## Step 3: search, planning and evaluation

Board evaluation and reward functions are ported first because every search AI
depends on them.

- `ai/evaluation`: `EvaluationFunction`, `SimpleEvaluationFunction`,
  `SimpleOptEvaluationFunction`, `SimpleSqrtEvaluationFunction*`,
  `LanchesterEvaluationFunction`, `EvaluationFunctionForwarding`.
- `ai/reward`: all reward functions.
- `ai/minimax`: alpha-beta / iterative-deepening family (`RTMinimax`,
  `IDRTMinimax`, `ABCD`, `IDABCD`).
- `ai/mcts`: `MCTSNode`, `UCT`, `UCTUnitActions`, `NaiveMCTS`,
  `TwoPhaseNaiveMCTS`, informed/belief-state variants.
- `ai/portfolio`: `PortfolioAI` and the greedy-search script portfolio
  (`PGS`, `UnitScript*`).
- `ai/stochastic`: probability distributions and the stochastic wrapper.
- `ai/montecarlo`: `MonteCarlo`.
- `ai/puppet`: configurable scripts, transposition/cache tables,
  `PuppetNoPlan`, `PuppetSearchAB`, `PuppetSearchMCTS`.
- `ai/ahtn`: Lisp tokenizer/parser, domain model (`Term`, `Symbol`, `Binding`,
  `HTNOperator`, `HTNMethod`, `DomainDefinition`), predefined operators, and the
  bounded-depth adversarial planner.

Variant policy: the family core is ported and tested; individual tuning variants
are thin wrappers over that core. If a variant depends on synthesis or
machine-learning state that is out of scope, it is left as an explicit
`Unsupported` registry entry rather than silently omitted.

## Step 4: machine learning

- `TrainingInstance`, `FeatureGenerator`, `FeatureGeneratorSimple`,
  `FeatureGeneratorComplex`, `FeatureGeneratorEmpty`.
- `DiscreteCPD`, `BayesianModel`, `BayesianModelByUnitTypeWithDefaultModel`,
  `CalibratedNaiveBayes`, `ActionInterdependenceModel`, `FeatureSelection`.
- Port as pure Rust; the current Java ML files do not depend on Weka.

## Commit policy

One commit per coherent subtype:

1. core contract
2. pathfinders
3. abstraction actions
4. abstraction strategies
5. evaluation/reward
6. minimax
7. MCTS
8. portfolio/stochastic/MonteCarlo
9. AHTN
10. ML
11. registry/docs/benchmarks

Progress is reported after each commit with tests and any intentional
deviations. Current implementation status, including the AHTN/Puppet
simplifications and the remaining non-step-3 variants, is tracked in
[`AI_PORT_STATUS.md`](AI_PORT_STATUS.md).
