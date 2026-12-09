# Bayesian ML quirk corrections

Scope: `rust/crates/microrts/src/ai/machinelearning/*` and
`tests/ai_machinelearning_fixed.rs`. The faithful Java-compatible models are
unchanged. Corrected variants live in
`rust/crates/microrts/src/ai/machinelearning/fixed.rs` and are re-exported from
`ai::machinelearning`.

Legend: **Bug** = wrong result or invalid output; **Quirk** = intentional or
harmless Java behaviour kept for fidelity; **Safety deviation** = Java crash /
`System.exit` / panic replaced by a `Result` or a defined fallback.

## Catalog

| # | Location | Classification | Java / faithful behaviour | Fixed behaviour |
|---|----------|----------------|---------------------------|-----------------|
| 1 | `calibrated_naive_bayes.rs:399-447` | **Bug** | `save` opens `<CalibratedNaiveBayes>` but closes `</SimpleNaiveBayes>` (line 447), so the file is not well formed and cannot be loaded back. | `CalibratedNaiveBayesFixed::save` closes `</CalibratedNaiveBayes>`; output differs from the faithful file only in that tag. |
| 2 | `discrete_cpd.rs:3-9,24,58,89` | **Quirk** + latent **Bug** | First dimension is called `Xvalues` but is the label axis; second is called `Yvalues` but is the feature-value axis. Models construct `DiscreteCPD(Ysize, Xsize)`. A file with swapped attributes loads silently and `distribution(label)` then uses the wrong row or a uniform fallback. | `DiscreteCPD::new_label_feature`, `try_add_labeled_observation`, `label_distribution`, and `validate_orientation`; fixed models reject swapped CPD dimensions on load/save. |
| 3 | `calibrated_naive_bayes.rs:282-318` | **Quirk** (dead code) | Java shuffles `possibleUnitActions` (line 113) but iterates the unshuffled `possibleUnitActionIndexes`, and computes an unused `predicted_y`. The log-likelihood is unaffected. The Rust port already omits the ineffective shuffle. | Fixed calibration consumes no RNG and computes no dead argmax. The corrected tie-break is applied where it matters: `cross_validation_fixed` shuffles the index list. |
| 4 | `feature_selection.rs:38-63` | **Bug** | `featureSetCrossValidationAccuracy` builds `X_reduced_l` (lines 46-58) then passes the original `X_l` to `crossValidation` (line 61), so `features` has no effect. | `feature_set_cross_validation_accuracy_reduced` evaluates the reduced matrix; the caller supplies a model built for that feature count. |
| 5 | `feature_selection.rs:217-221`; `calibrated_naive_bayes.rs:333-352` | **Quirk** / **Safety deviation** | Java `new Random()` is unseeded, so fold assignment is not reproducible; each candidate feature subset gets a different split. | `assign_folds` uses seeded Fisher-Yates + round-robin, producing balanced folds; `cross_validation_fixed` takes an explicit seed and uses one split for all candidates. |
| 6 | `feature_selection.rs:250-251`; `calibrated_naive_bayes.rs:320-378` | **Bug** (side effect) | Cross-validation leaves the model trained on the last fold, and feature selection leaves it trained on the *last candidate* rather than the selected one. | `cross_validation_fixed` / `feature_selection_by_cross_validation_seeded` train fresh clones per fold and leave the caller's training state untouched. |
| 7 | `calibrated_naive_bayes.rs:340-374`; `action_interdependence_model.rs:357-391` | **Quirk** (efficiency) | Within one greedy pass every candidate starts from the same `best_selection`, so at most the last improving feature is kept and further passes are needed. | Fixed greedy selection updates the current selection immediately and stops when a full pass makes no improvement. |
| 8 | `calibrated_naive_bayes.rs:299-303`; `feature_selection.rs:313-318` | **Safety deviation** | Java prints diagnostics and calls `System.exit(1)` on a zero-probability observed action. | Faithful Rust already returns an error; fixed cross-validation rejects non-finite or non-positive observed probabilities with an error. |
| 9 | `calibrated_naive_bayes.rs:187-195`; `action_interdependence_model.rs:144-157` | **Bug** | `clearTraining` resets the CPDs and action priors but leaves `prior_distribution` (and, for CNB, `selectedFeatures`) stale. | Fixed `clear_training` also sets `prior_distribution = None`; feature selection is kept as configuration. |
| 10 | `by_unit_type.rs:114-124` | **Safety deviation** | `clearTraining` on a fresh wrapper dereferences a null `defaultModel` (Java NPE). | `BayesianModelByUnitTypeWithDefaultModelFixed::clear_training` creates the default model from the template and clears it. |
| 11 | `bayesian_model.rs:179-203` | **Bug** / **Safety** | `filterByPossibleActionIndexes` divides by zero when legal actions have no mass, yielding NaNs (and `predictMax` then returns 0). | `filter_by_possible_action_indexes_fixed` returns a uniform distribution over the legal indexes; empty/out-of-range inputs are errors. |
| 12 | `discrete_cpd.rs:104-113` | **Safety deviation** | `addObservation` panics on an out-of-range index (Java throws `ArrayIndexOutOfBoundsException`). | `DiscreteCPD::try_add_labeled_observation` returns a `Result`; fixed models validate before adding. |
| 13 | `by_unit_type.rs:164-178` | **Quirk** (semantic inconsistency) | `featureSelectionByGainRatio` passes the full data set to every existing per-unit model instead of partitioning like `train`/cross-validation. | Not changed: partitioning would alter trained model files. Documented as a risk; callers should select features before `train`, or use the default model. |
| 14 | `calibrated_naive_bayes.rs:174-185`; `action_interdependence_model.rs:132-142`; `by_unit_type.rs:104-112` | **Quirk** (intentional) | `clone` returns a fresh, untrained model; the wrapper template mechanism relies on this. | Preserved in the fixed variants so templates and fold factories keep working. |
| 15 | `calibrated_naive_bayes.rs:197-261`; `action_interdependence_model.rs:159-280` | **Quirk** (intentional) | `train` is additive; only `clearTraining` resets counts. The Java pretraining pipeline relies on this. | Preserved; fixed cross-validation avoids the issue by using fresh clones. |
| 16 | `by_unit_type.rs:18-22` | **Safety / determinism deviation** | Java `HashMap<UnitType, _>` has unspecified iteration/save order. | Faithful port already uses `BTreeMap` for deterministic XML. Preserved. |
| 17 | `discrete_cpd.rs:144-153` | **Quirk** | `distribution(Xvalue)` returns a uniform vector when `Xvalue >= Xvalues` instead of throwing. | Preserved in `DiscreteCPD`; fixed models never call it with an out-of-range label because dimensions are validated. |
| 18 | `action_interdependence_model.rs:577-590` | **Quirk** | When the accumulated mass is zero, the model fills a uniform distribution over *all* `Ysize` labels, not only legal actions. | Preserved; `filter_by_possible_action_indexes_fixed` provides a legal-only fallback at the filtering boundary. |
| 19 | `calibrated_naive_bayes.rs:399-404` | **Safety deviation** | Saving an untrained model dereferences a null prior (Java NPE). | Faithful and fixed both return a clear error; XML cannot represent a null prior. |
| 20 | `feature_selection.rs:172-333` | **Bug** (side effect) | The public CV helper trains the passed model and leaves it on the last fold. | `cross_validation_fixed` takes `&dyn BayesianModel`, clones per fold, and never trains the caller. |

## Corrected variants and constructors

- `CalibratedNaiveBayesFixed` (`fixed.rs`): well-formed XML, stale-prior clear,
  dimension validation, seeded cross-validation feature selection, legal-only
  zero-mass filtering, strict train row/label length checks.
- `ActionInterdependenceModelFixed`: dimension/matrix validation, stale-prior
  clear, strict train lengths, seeded CV feature selection, legal-only
  zero-mass filtering.
- `BayesianModelByUnitTypeWithDefaultModelFixed`: fresh-wrapper
  `clear_training`; everything else delegates to the faithful wrapper.
- `BayesianModelDistribution`: adapts any `BayesianModel` to
  `UnitActionProbabilityDistribution`, so fixed models can back
  `InformedNaiveMCTS` without adding an AI family.
- `DiscreteCPD::new_label_feature`, `try_add_labeled_observation`,
  `label_distribution`, `label_distribution_laplace`, `validate_orientation`.
- Helpers: `assign_folds`, `shuffle_indexes`, `choose_best_index`,
  `filter_by_possible_action_indexes_fixed`, `cross_validation_fixed`,
  `cross_validation_fixed_with_factory`,
  `feature_set_cross_validation_accuracy_reduced`.

No registry names were added because the ML package is not exposed as a
standalone AI in either Java or the Rust port; the model-backed path is the
`BayesianModelDistribution` bias used with `InformedNaiveMCTS`.

## Behaviour changes (fixed variants only)

1. CNB XML is parseable and byte-identical to the faithful output except for
   the closing tag.
2. Swapped CPD dimensions are rejected with a clear error instead of silently
   changing predictions.
3. `clear_training` removes the stale prior, so post-clear predictions use a
   uniform prior over freshly zeroed CPDs.
4. Cross-validation fold assignment is reproducible and balanced; all feature
   subsets in one selection run use the same split.
5. Cross-validation and fixed feature selection never train the caller's model.
6. Tie-breaking shuffles the legal index list, so ties are not biased toward
   the first legal action.
7. Zero-mass legal filtering yields a uniform legal distribution rather than
   NaNs.
8. `featureSetCrossValidationAccuracy` honours its `features` argument.
9. Invalid CPD observations are reported instead of panicking.

## Tests

`rust/crates/microrts/tests/ai_machinelearning_fixed.rs`:

- `discrete_cpd_fixed_orientation_api_and_fallible_observation`
- `calibrated_naive_bayes_fixed_xml_is_well_formed_and_round_trips`
- `fixed_models_reject_swapped_cpd_dimensions`
- `fixed_clear_training_also_clears_the_stale_prior`
- `fixed_clear_training_on_a_fresh_wrapper_succeeds`
- `assign_folds_is_balanced_and_seeded`
- `fixed_tie_break_shuffles_the_index_list`
- `fixed_filter_uses_uniform_fallback_on_zero_mass`
- `fixed_cross_validation_is_seeded_and_does_not_train_the_caller`
- `fixed_feature_selection_is_deterministic_and_leaves_training_untouched`
- `fixed_reduced_feature_cross_validation_actually_uses_the_reduced_matrix`
- `fixed_action_interdependence_xml_round_trip`
- `fixed_pretrained_wrapper_round_trips_and_backs_an_ai_game` (loads the
  pretrained AIM-WR wrapper, round-trips it, and runs a 12-cycle legal 8x8
  `basesWorkers8x8` game against `PassiveAI` with `InformedNaiveMCTS` using the
  model as its bias).

## Cross-cutting findings

- The Rust faithful port already replaced all Java `System.exit` paths with
  `Result` errors and the unseeded `Collections.shuffle` calls with no-ops or
  explicit RNGs; the remaining fidelity gaps are the CNB closing tag, dead
  feature reduction, stale priors, and the missing CPD orientation check.
- `CrossValidation`'s `Xsizes`/`Ysize` computation is dead in Java and remains
  dead in the faithful Rust port. It is not needed for the fixed implementation.
- The pretrained models use `Ysize=69` while the v1 UTT exposes 65 actions;
  indexes 65-68 are never legal. Fixed validation accepts this because the CPD
  label axis is 69 and the feature axes match `Xsizes`.
- `BayesianModelByUnitTypeWithDefaultModel::featureSelectionByGainRatio` has
  the same partition inconsistency in Java and Rust; it is the main remaining
  semantic quirk outside the requested correction list.

## Risk

- Fixed models are source/API additions only; no faithful behaviour changed.
- The fixed CNB save output is intentionally different from Java's broken file
  (one closing tag). The fixed file is well formed and can be loaded by Java's
  `CalibratedNaiveBayes(Element)` constructor and by the Rust loaders; Java's
  own saved files remain intentionally unloadable until repaired.
- `cross_validation_fixed` rejects `nfolds < 2` and `nfolds > instances`;
  callers that relied on Java's empty-fold behaviour must clamp the fold count.
  The fixed trait entry points do this automatically (`min(10, instances)`).
- Fixed tie-breaking consumes the seeded RNG, so accuracy can differ from the
  faithful CV on exact ties. Accuracy/LL on non-tied data are unchanged.
