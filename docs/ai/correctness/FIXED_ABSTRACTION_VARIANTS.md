# Fixed abstraction / Coac / mayari variants

Faithful ports are exposed as `<Name>Java`; corrected controllers use the
unsuffixed `<Name>`. The implementation types and scoped aliases retain their
`Fixed` class names (for example `CoacAIFixed` and
`ai.fixed.coac.CoacAIFixed`), but the short canonical names are `CoacAIJava`
and `CoacAI`.

## Quirk audit

| Area | Behavior | File | Class | Handling |
| --- | --- | --- | --- | --- |
| Abstraction | `findBuildingPosition` receives a `PhysicalGameState`; pending move/produce destinations are treated as free, so workers can be assigned overlapping build cells | `ai/abstraction.rs` (`find_building_position`) | Bug | `*Fixed` variants use `GameState::get_all_free` |
| Abstraction | Failed `findBuildingPosition` (`-1`) still queues `Build` at `(-1, 0)`; the action never completes and permanently blocks retries for that type | `ai/abstraction.rs` (`java_build_if_not_already_building`) | Bug | fixed helper does not queue a build when no position exists |
| Abstraction | Rush/defense charge a base/barracks cost even when `buildIfNotAlreadyBuilding` returns false | `rush_base.rs`, `defense_base.rs` | Bug (bookkeeping) | fixed variants charge only on success |
| cRush | `CRush_V1.rangedUnitBehavior` shares `closestDistance` between enemy and barracks scans | `ai/abstraction/crush.rs` | Bug | separate nearest distances in `CRush_V1Fixed` |
| cRush | `CRush_V2` shares one distance across enemy, barracks, base and enemy-base scans | `ai/abstraction/crush.rs` | Bug | separate distances in `CRush_V2Fixed` |
| cRush | `CRanged_Tactic` treats neutral (`player == -1`) units as enemies when counting bases/army | `ai/abstraction/crush.rs` | Bug | neutral units excluded in fixed mode |
| Coac | Barracks build position ignores terrain and pending reservations (only current unit occupancy is checked) | `ai/bots/coac.rs` (`build_barracks`) | Bug | `CoacAI` uses `GameState::free` |
| Coac | `HarvestReturn.completed` checks only the resource target; a carrier walks to a dead base forever | `ai/bots/coac.rs` | Bug | `CoacAI` also completes when the base dies |
| Coac | `isBaseSeparated` tests `pos` instead of the candidate neighbour | `ai/bots/coac.rs` | Quirk | preserved (strategy behavior) |
| Coac | `moveAwayFrom` result overwritten by `TrueIdle` | `ai/bots/coac.rs` | Quirk | preserved |
| Coac | `TrainDirection` completes after an illegal direction and the `<= 8` double-train booking | `ai/bots/coac.rs` | Quirk | preserved |
| mayari | `tryMoveAway` validates the move for the pursuer (`b`) instead of the mover (`a`) | `ai/bots/mayari.rs` | Bug | `Mayari` validates `a` |
| mayari | `bestBuildWorkerDir` applies the direction twice (`posFree(neighbour, direction)`) | `ai/bots/mayari.rs` | Bug | fixed checks the candidate once |
| mayari | `(int) 1.2 * enemyPower` truncates `1.2` to `1` before multiplying | `ai/bots/mayari.rs` | Bug | fixed uses `power > 1.2 * enemyPower` |
| mayari | Planned attacks book the attacker's max hit points instead of max damage | `ai/bots/mayari.rs` | Bug | fixed books max damage, matching in-flight attacks |
| mayari | `soonInAttackRange` / `inAttackRange` compare Euclidean distance to `attackRange` | `ai/bots/mayari.rs` | Quirk (consistent with the engine) | preserved |
| Coac / mayari | faithful `CoacAIJava`/`MayariJava` use a seeded `JavaRandom` fallback; corrected variants use a native Rust RNG | bot modules | Safety/determinism deviation | preserved |

## Registry names

Abstraction (`ai.fixed.abstraction.*`):

- `WorkerRush`, `LightRush`, `HeavyRush`, `RangedRush` (`*Java` for the faithful ports)
- `WorkerDefense`, `LightDefense`, `HeavyDefense`,
  `RangedDefense` (`*Java` for the faithful ports)
- `POWorkerRush`, `POLightRush`, `POHeavyRush`,
  `PORangedRush` (`*Java` for the faithful ports)
- `WorkerRushPlusPlus`
- `CRush_V1`, `CRush_V2`

Bots:

- `CoacAI` / `ai.fixed.coac.CoacAIFixed` (`CoacAIJava` is faithful)
- `Mayari` / `ai.fixed.mayari.MayariFixed` (`MayariJava` is faithful)

## Tests

`tests/ai_fixed_variants.rs` covers the corrected building-position search
(pending reservations and missing positions), cRush separate-distance and
neutral-enemy scans, Coac wall placement, registry names, and 8x8 legal smoke
games for every fixed controller. Module unit tests cover `HarvestReturn`
completion, mayari move validation, build-direction checks, over-powering and
planned damage bookkeeping.
