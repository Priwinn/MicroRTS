//! Bayesian machine-learning models (`ai.machinelearning.bayes`).
//!
//! This is a faithful port of the Java Bayes family used by the pretrained
//! action models shipped in `data/bayesianmodels`:
//!
//! * `TrainingInstance`, `FeatureGenerator`, `FeatureGeneratorEmpty`,
//!   `FeatureGeneratorSimple`, `FeatureGeneratorComplex`
//! * `DiscreteCPD`
//! * `FeatureSelection`
//! * `BayesianModel`, `CalibratedNaiveBayes`, `ActionInterdependenceModel`,
//!   `BayesianModelByUnitTypeWithDefaultModel`
//!
//! Java quirks reproduced (and documented at the relevant definitions):
//!
//! * `CalibratedNaiveBayes.save` writes the closing tag `</SimpleNaiveBayes>`
//!   even though it opened `<CalibratedNaiveBayes>`; the produced file is not
//!   well formed and cannot be loaded back as-is.
//! * `DiscreteCPD` calls its first dimension `Xvalues` and its second
//!   `Yvalues`, but the Bayesian models construct it as
//!   `new DiscreteCPD(Ysize, Xsize)` and index it as `counts[label][value]`.
//! * `train` is additive: it does not clear the CPD counts. Only
//!   `clear_training` does. The pretraining pipeline relies on this (it runs
//!   cross-validation and then trains on the full data without clearing).
//! * Cloning a model in Java (`clone`) creates a fresh, untrained model with
//!   the same hyperparameters; learned distributions are not copied.
//! * Feature selection by cross-validation leaves the model trained on the
//!   last cross-validation fold.
//! * `FeatureSelection.featureSetCrossValidationAccuracy` builds the reduced
//!   feature matrix and then ignores it, evaluating the full feature set.
//! * `FeatureSelection.crossValidation` computes `Xsizes`/`Ysize` but never
//!   uses them, and Java's `new Random()` makes the fold assignment
//!   non-deterministic. The Rust entry points take an explicit `JavaRandom`;
//!   where the Java API has no seed parameter, feature selection uses the
//!   deterministic seed sequence 0, 1, 2, ... (a fresh RNG per call, as in
//!   Java), and the standalone helpers default to seed 0.
//! * Calibration shuffles the legal-action list but then iterates the
//!   unshuffled index list, so the shuffle has no effect.
//! * `BayesianModelByUnitTypeWithDefaultModel.clearTraining` dereferences a
//!   null default model on a fresh wrapper (Java `NullPointerException`); the
//!   Rust method reports it as an error.
//!
//! Debug `System.out` traces and `System.exit(1)` calls are not reproduced;
//! they are replaced by `Result` errors where they affect control flow.
//!
//! Corrected variants live in [`fixed`]. They leave the faithful types above
//! untouched and add:
//!
//! * `CalibratedNaiveBayesFixed`, which writes a matching closing XML tag.
//! * `ActionInterdependenceModelFixed` and
//!   `BayesianModelByUnitTypeWithDefaultModelFixed`.
//! * Eager `DiscreteCPD` orientation validation on fixed load/save.
//! * `clear_training` implementations that also clear the stale prior.
//! * Seeded, balanced cross-validation (`cross_validation_fixed`) that trains
//!   fresh models per fold and shuffles the legal index list for tie-breaking.
//! * `feature_set_cross_validation_accuracy_reduced`, which actually evaluates
//!   the reduced feature matrix.
//! * `filter_by_possible_action_indexes_fixed`, which returns a uniform legal
//!   distribution instead of NaNs on zero mass.
//! * `BayesianModelDistribution`, a bridge from any model to the
//!   `UnitActionProbabilityDistribution` used by `InformedNaiveMCTS`.

pub mod action_interdependence_model;
pub mod bayesian_model;
pub mod by_unit_type;
pub mod calibrated_naive_bayes;
pub mod discrete_cpd;
pub mod feature_selection;
pub mod featuregeneration;
pub mod fixed;
mod model_xml;

pub use action_interdependence_model::ActionInterdependenceModel;
pub use bayesian_model::{
    filter_by_possible_action_indexes, generate_all_possible_unit_actions, BayesianModel,
    BayesianModelBase, ESTIMATION_COUNTS, ESTIMATION_LAPLACE, LAPLACE_BETA,
};
pub use by_unit_type::BayesianModelByUnitTypeWithDefaultModel;
pub use calibrated_naive_bayes::CalibratedNaiveBayes;
pub use discrete_cpd::DiscreteCPD;
pub use feature_selection::{
    cross_validation, cross_validation_seeded, entropy, feature_gain_ratio,
    feature_set_cross_validation_accuracy, java_double_compare,
};
pub use featuregeneration::{
    FeatureGenerator, FeatureGeneratorComplex, FeatureGeneratorEmpty, FeatureGeneratorSimple,
    TrainingInstance,
};
pub use fixed::{
    assign_folds, choose_best_index, cross_validation_fixed, cross_validation_fixed_with_factory,
    feature_set_cross_validation_accuracy_reduced, filter_by_possible_action_indexes_fixed,
    shuffle_indexes, ActionInterdependenceModelFixed, BayesianModelByUnitTypeWithDefaultModelFixed,
    BayesianModelDistribution, CalibratedNaiveBayesFixed,
};

/// The Java class this module's `NaiveBayes` primitive grew into. Keeping the
/// alias makes the historical name discoverable without keeping a second,
/// simplified implementation.
pub type NaiveBayes = CalibratedNaiveBayes;
