# Java quirk corrections

The ports in `rust/crates/microrts/src/ai` are **faithful** to the Java
reference, including documented bugs. This work adds separate corrected
variants without changing the faithful controllers.

## Naming and registry

- Corrected types use a `Fixed` suffix, for example `AHTNAIFixed`,
  `UCTFixed`, `PuppetNoPlanFixed`, `CoacAIFixed`.
- Registry names expose both the short and a scoped name:
  - `"AHTNAIFixed"` and `"ai.fixed.ahtn.AHTNAIFixed"`
  - `"CoacAIFixed"` and `"ai.fixed.coac.CoacAIFixed"`
- The faithful type remains the default. Existing Java-class aliases are
  unchanged.
- Corrected variants may intentionally produce different action streams and
  must not be added to the Java-exact standard matrix.

## Classification

| Class | Meaning | Action |
| --- | --- | --- |
| **Bug** | Contradicts the obvious intent, crashes, corrupts state, or makes a search/statistic invalid | correct in `*Fixed` |
| **Quirk** | Intentional-looking Java behavior that changes strategy but is not obviously wrong | preserve in faithful port; document; usually do not change in `*Fixed` |
| **Safety deviation** | Java NPE/OOB/`System.exit` that Rust already converts to `Result`/`None` | keep safety behavior |

## Catalog

The table is filled as each family audit completes.

| Family | Documented behavior | Class | Corrected variant |
| --- | --- | --- | --- |
| AHTN | `can-produce` looks up `p1` instead of `p2` in `firstMatch`/`allMatches` | Bug | pending |
| AHTN | `direction.firstMatch` returns null for variables | Bug | pending |
| AHTN | `!wait` uses `updatedTermCycle == -1` for operator-only nodes | Bug | pending |
| AHTN | `SimpleSqrtEvaluationFunction3` does integer HP division before `sqrt` | Bug | pending |
| MCTS | `UCT` allows `budget + 1` playouts | Bug (off-by-one) | pending |
| MCTS | `UCTUnitActionsNode` uses `sqrt(log(parent/child))` | Bug (formula) | pending |
| MCTS | BS1 reset only clears pre-game state; BS1 tie branch unreachable | Bug | pending |
| Puppet | Choice-point stores collection position instead of enum ordinal | Bug | pending |
| Puppet | `nextPlayerInSimultaneousNode` uses the wrong player after a move | Bug | pending |
| Puppet | Clone is documented as broken | Bug | pending |
| Puppet | Statistics divide by zero after reset | Bug (statistics) | pending |
| Puppet | Flood-fill cache keeps stale distances | Bug | pending |
| Minimax | ABCD simultaneous-node player bookkeeping | Bug | pending |
| Minimax | `IDRTMinimaxRandomized` silently runs non-randomized search | Bug | pending |
| Abstraction | Rush build-position ignores terrain/occupied cells | Bug | pending |
| Abstraction | cRush shared-distance target bookkeeping | Bug | pending |
| Coac | Build position ignores terrain/occupied cells | Bug | pending |
| mayari | Move validation checks `b` instead of `a`; direction applied twice | Bug | pending |
| Droplet | Building scan order, failed-build `-1`, stale base, `m==4` harvest abort | pending audit | pending |
| GRojoA3N | Produced-type check uses source type; Barracks cost charged for Base | pending audit | pending |
| Izanagi | Portfolio null fallback and CMAB edge cases | pending audit | pending |
| MixedBot/Tiamat | HP bucketing divide-by-zero, budget forwarding, empty portfolio clone | pending audit | pending |
| ML | CalibratedNaiveBayes closing tag, CPD dimensions, calibration shuffle, cross-validation reduction | pending audit | pending |

## Validation policy

Each corrected variant needs:

- a unit test that demonstrates the corrected behavior,
- a legality/smoke test on 8x8,
- a note in the module docs explaining the deviation from Java,
- no change to the faithful controller's tests or action streams.
