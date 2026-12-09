//! Corrected ("Fixed") variants of the Bayesian ML models.
//!
//! The faithful implementations in the sibling modules preserve the Java
//! behaviour, including its bugs. This module adds separate fixed variants so
//! that callers can opt into well-formed XML, eager dimension validation,
//! deterministic cross-validation and non-panicking observation updates
//! without changing the faithful models.
//!
//! Corrections implemented here:
//!
//! * `CalibratedNaiveBayesFixed` closes `<CalibratedNaiveBayes>` with the same
//!   tag, so saved models parse and round-trip.
//! * `DiscreteCPD` orientation is validated when a fixed model is loaded or
//!   saved; a file with swapped `Xvalues`/`Yvalues` is rejected instead of
//!   silently predicting from the wrong row.
//! * `clear_training` also clears the prior distribution (Java leaves it
//!   stale).
//! * Cross-validation uses balanced, seeded folds and shuffles the legal
//!   action-index list (not the unused action list) for tie-breaking.
//! * `cross_validation_fixed` trains fresh models per fold, so the caller's
//!   model is not left trained on the last fold.
//! * `feature_set_cross_validation_accuracy_reduced` actually evaluates the
//!   reduced feature matrix.
//! * `BayesianModelByUnitTypeWithDefaultModelFixed::clear_training` works on a
//!   fresh wrapper instead of reporting a null-default-model error.
//! * `filter_by_possible_action_indexes_fixed` returns a uniform distribution
//!   over the legal actions when the legal mass is zero instead of NaNs.
//! * `DiscreteCPD::try_add_labeled_observation` reports invalid indexes with
//!   a `Result` instead of panicking.

use std::rc::Rc;

use crate::action::UnitAction;
use crate::action::NUMBER_OF_ACTION_TYPES;
use crate::ai::stochastic::UnitActionProbabilityDistribution;
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};
use crate::xml::XmlWriter;
use roxmltree::Node;

use super::action_interdependence_model::ActionInterdependenceModel;
use super::bayesian_model::{BayesianModel, BayesianModelBase};
use super::by_unit_type::BayesianModelByUnitTypeWithDefaultModel;
use super::calibrated_naive_bayes::CalibratedNaiveBayes;
use super::feature_selection::select_features_by_gain_ratio;
use super::featuregeneration::{relative_action, FeatureGenerator, TrainingInstance};
use super::model_xml;

/// Offset used to derive the tie-breaking RNG from the fold seed, keeping fold
/// assignment independent of how many ties are broken.
const TIE_SEED_OFFSET: i64 = 0x9E37_79B9_7F4A_7C15u64 as i64;

fn check_len(actual: usize, expected: usize, what: &str) -> Result<()> {
    if actual != expected {
        return Err(Error::invalid(format!(
            "{what} has {actual} values, expected {expected}"
        )));
    }
    Ok(())
}

/// Assign instance indexes to balanced folds using a seeded Fisher-Yates
/// shuffle followed by round-robin distribution.
///
/// Java's `FeatureSelection.crossValidation` uses an unseeded `new Random()`
/// and independent `nextInt(nfolds)` draws, which is neither reproducible nor
/// guaranteed to fill every fold. The corrected version is deterministic for a
/// given seed and gives every fold either `n/nfolds` or `n/nfolds + 1`
/// instances.
pub fn assign_folds(n_instances: usize, nfolds: usize, seed: i64) -> Result<Vec<Vec<usize>>> {
    if nfolds < 2 {
        return Err(Error::invalid(
            "cross-validation needs at least two folds".to_string(),
        ));
    }
    if nfolds > n_instances {
        return Err(Error::invalid(format!(
            "cross-validation has {n_instances} instances but {nfolds} folds"
        )));
    }
    let mut order: Vec<usize> = (0..n_instances).collect();
    let mut rng = JavaRandom::new(seed);
    shuffle_indexes(&mut rng, &mut order)?;
    let mut folds = vec![Vec::new(); nfolds];
    for (position, index) in order.into_iter().enumerate() {
        folds[position % nfolds].push(index);
    }
    Ok(folds)
}

/// Fisher-Yates shuffle driven by `java.util.Random`, matching
/// `Collections.shuffle`'s draw order.
pub fn shuffle_indexes(rng: &mut JavaRandom, indexes: &mut [usize]) -> Result<()> {
    if indexes.len() > i32::MAX as usize {
        return Err(Error::invalid(
            "cannot shuffle more than i32::MAX indexes".to_string(),
        ));
    }
    for i in (1..indexes.len()).rev() {
        let j = rng.next_int(i as i32 + 1) as usize;
        indexes.swap(i, j);
    }
    Ok(())
}

/// Choose the highest-probability legal action after shuffling the index list.
///
/// This is the corrected version of Java's shuffle/argmax pattern: Java
/// shuffles `possibleUnitActions` but then iterates the unshuffled
/// `possibleUnitActionIndexes`, so ties always favour the first legal action.
/// Shuffling the index list makes tie-breaking genuinely random while keeping
/// the same strict-greater-than comparison.
pub fn choose_best_index(
    distribution: &[f64],
    indexes: &[usize],
    rng: &mut JavaRandom,
) -> Result<usize> {
    if indexes.is_empty() {
        return Err(Error::invalid(
            "cannot choose among an empty action-index list".to_string(),
        ));
    }
    let mut order = indexes.to_vec();
    shuffle_indexes(rng, &mut order)?;
    let mut best = *order
        .first()
        .ok_or_else(|| Error::invalid("empty action-index list".to_string()))?;
    let mut best_value = *distribution.get(best).ok_or_else(|| {
        Error::invalid(format!(
            "distribution has {} entries, action index is {best}",
            distribution.len()
        ))
    })?;
    if !best_value.is_finite() {
        return Err(Error::invalid(
            "prediction contains a non-finite probability".to_string(),
        ));
    }
    for index in order.iter().skip(1) {
        let value = *distribution.get(*index).ok_or_else(|| {
            Error::invalid(format!(
                "distribution has {} entries, action index is {index}",
                distribution.len()
            ))
        })?;
        if !value.is_finite() {
            return Err(Error::invalid(
                "prediction contains a non-finite probability".to_string(),
            ));
        }
        if value > best_value {
            best = *index;
            best_value = value;
        }
    }
    Ok(best)
}

/// Corrected `filterByPossibleActionIndexes`.
///
/// The faithful version divides by zero when the legal actions have no mass,
/// producing NaNs. The fixed version normalizes the legal mass when it is
/// positive and otherwise returns a uniform distribution over the legal
/// actions.
pub fn filter_by_possible_action_indexes_fixed(
    distribution: &[f64],
    indexes: &[usize],
) -> Result<Vec<f64>> {
    if indexes.is_empty() {
        return Err(Error::invalid(
            "cannot filter by an empty action-index list".to_string(),
        ));
    }
    let mut legal = vec![false; distribution.len()];
    let mut accum = 0.0;
    for index in indexes {
        if *index >= distribution.len() {
            return Err(Error::invalid(format!(
                "distribution has {} entries, action index is {index}",
                distribution.len()
            )));
        }
        if !distribution[*index].is_finite() {
            return Err(Error::invalid(
                "prediction contains a non-finite probability".to_string(),
            ));
        }
        legal[*index] = true;
        accum += distribution[*index];
    }
    let mut filtered = vec![0.0; distribution.len()];
    if accum > 0.0 {
        for (index, value) in distribution.iter().enumerate() {
            if legal[index] {
                filtered[index] = *value / accum;
            }
        }
    } else {
        let uniform = 1.0 / indexes.len() as f64;
        for index in indexes {
            filtered[*index] = uniform;
        }
    }
    Ok(filtered)
}

/// Run cross-validation with balanced seeded folds, corrected tie-breaking and
/// fresh models per fold.
///
/// `make_model` must return a new, untrained model with the desired
/// hyperparameters (and, for feature selection, the candidate feature mask).
/// The caller's model is never trained or otherwise mutated.
#[allow(clippy::too_many_arguments)]
pub fn cross_validation_fixed_with_factory(
    make_model: &dyn Fn() -> Box<dyn BayesianModel>,
    x: &[Vec<i32>],
    y: &[usize],
    instances: &[TrainingInstance],
    all_possible_actions: &[UnitAction],
    nfolds: usize,
    seed: i64,
) -> Result<(f64, f64)> {
    if x.len() != y.len() || x.len() != instances.len() {
        return Err(Error::invalid(format!(
            "cross-validation data sizes differ: x={}, y={}, instances={}",
            x.len(),
            y.len(),
            instances.len()
        )));
    }
    if x.is_empty() {
        return Err(Error::invalid(
            "cross-validation needs at least one instance".to_string(),
        ));
    }
    let unit_types = instances
        .first()
        .ok_or_else(|| Error::invalid("cross-validation needs at least one instance".to_string()))?
        .gs
        .utt()
        .unit_types
        .len();
    let folds = assign_folds(x.len(), nfolds, seed)?;
    let mut tie_rng = JavaRandom::new(seed.wrapping_add(TIE_SEED_OFFSET));

    let mut correct_per_unit = vec![0.0; unit_types];
    let mut total_per_unit = vec![0.0; unit_types];
    let mut loglikelihood_per_unit = vec![0.0; unit_types];

    for (fold, test_indexes) in folds.iter().enumerate() {
        if test_indexes.is_empty() {
            continue;
        }
        let mut x_training = Vec::new();
        let mut y_training = Vec::new();
        let mut i_training = Vec::new();
        for (other, indexes) in folds.iter().enumerate() {
            if other == fold {
                continue;
            }
            for index in indexes {
                x_training.push(x[*index].clone());
                y_training.push(y[*index]);
                i_training.push(instances[*index].clone());
            }
        }

        let mut model = make_model();
        model.train(&x_training, &y_training, &i_training)?;

        let mut fold_correct_per_unit = vec![0.0; unit_types];
        let mut fold_total_per_unit = vec![0.0; unit_types];
        let mut fold_loglikelihood_per_unit = vec![0.0; unit_types];

        for test_index in test_indexes {
            let instance = &instances[*test_index];
            let unit = instance
                .unit()
                .ok_or_else(|| Error::invalid("cross-validation instance has no unit"))?;
            let possible_actions = unit.get_unit_actions(instance.gs.pgs(), instance.gs.utt(), 10);
            let mut possible_indexes = Vec::with_capacity(possible_actions.len());
            for action in &possible_actions {
                let relative = relative_action(unit, action);
                let action_index = all_possible_actions
                    .iter()
                    .position(|candidate| candidate == &relative)
                    .ok_or_else(|| Error::invalid(format!("unknown action: {relative}")))?;
                possible_indexes.push(action_index);
            }
            if possible_actions.len() <= 1 {
                continue;
            }
            if unit.type_id >= unit_types {
                return Err(Error::invalid(format!(
                    "unit type {} out of range for {unit_types} types",
                    unit.type_id
                )));
            }

            let predicted_distribution = model.predict_distribution(&x[*test_index], instance)?;
            let predicted_distribution = filter_by_possible_action_indexes_fixed(
                &predicted_distribution,
                &possible_indexes,
            )?;
            let actual_y = y[*test_index];
            if !possible_indexes.contains(&actual_y) {
                // Same skip as Java: the recorded action is not legal in the
                // reconstructed state, so it carries no accuracy information.
                continue;
            }
            let predicted_y =
                choose_best_index(&predicted_distribution, &possible_indexes, &mut tie_rng)?;
            if predicted_y == actual_y {
                fold_correct_per_unit[unit.type_id] += 1.0;
            }
            fold_total_per_unit[unit.type_id] += 1.0;
            let probability = *predicted_distribution
                .get(actual_y)
                .ok_or_else(|| Error::invalid("prediction shorter than actual action index"))?;
            if !probability.is_finite() || probability <= 0.0 {
                return Err(Error::invalid(
                    "cross-validation produced a zero or non-finite probability for the observed action",
                ));
            }
            fold_loglikelihood_per_unit[unit.type_id] += probability.ln();
        }

        for index in 0..unit_types {
            correct_per_unit[index] += fold_correct_per_unit[index];
            total_per_unit[index] += fold_total_per_unit[index];
            loglikelihood_per_unit[index] += fold_loglikelihood_per_unit[index];
        }
    }

    let correct: f64 = correct_per_unit.iter().sum();
    let total: f64 = total_per_unit.iter().sum();
    if total == 0.0 {
        return Err(Error::invalid(
            "cross-validation found no evaluable instances".to_string(),
        ));
    }
    let loglikelihood: f64 = loglikelihood_per_unit.iter().sum();
    Ok((correct / total, loglikelihood / total))
}

/// Run [`cross_validation_fixed_with_factory`] using fresh clones of `model`
/// for every fold.
#[allow(clippy::too_many_arguments)]
pub fn cross_validation_fixed(
    model: &dyn BayesianModel,
    x: &[Vec<i32>],
    y: &[usize],
    instances: &[TrainingInstance],
    all_possible_actions: &[UnitAction],
    nfolds: usize,
    seed: i64,
) -> Result<(f64, f64)> {
    let make_model = || model.clone_box();
    cross_validation_fixed_with_factory(
        &make_model,
        x,
        y,
        instances,
        all_possible_actions,
        nfolds,
        seed,
    )
}

/// Corrected `FeatureSelection.featureSetCrossValidationAccuracy`.
///
/// Java builds `X_reduced_l` and then passes the original `X_l` to
/// `crossValidation`, so the `features` argument has no effect. The fixed
/// helper evaluates the reduced matrix. `model` must have been constructed for
/// the reduced feature set, i.e. its feature count must equal
/// `features.len()`.
#[allow(clippy::too_many_arguments)]
pub fn feature_set_cross_validation_accuracy_reduced(
    model: &dyn BayesianModel,
    x: &[Vec<i32>],
    y: &[usize],
    instances: &[TrainingInstance],
    all_possible_actions: &[UnitAction],
    features: &[usize],
    nfolds: usize,
    seed: i64,
) -> Result<f64> {
    if features.is_empty() {
        return Err(Error::invalid(
            "feature-set cross-validation needs at least one feature".to_string(),
        ));
    }
    let mut x_reduced = Vec::with_capacity(x.len());
    for (row_index, row) in x.iter().enumerate() {
        let mut reduced = Vec::with_capacity(features.len());
        for feature in features {
            reduced.push(*row.get(*feature).ok_or_else(|| {
                Error::invalid(format!(
                    "feature index {feature} out of range in row {row_index}"
                ))
            })?);
        }
        x_reduced.push(reduced);
    }
    let (accuracy, _) = cross_validation_fixed(
        model,
        &x_reduced,
        y,
        instances,
        all_possible_actions,
        nfolds,
        seed,
    )?;
    Ok(accuracy)
}

/// Corrected `CalibratedNaiveBayes`.
pub struct CalibratedNaiveBayesFixed {
    pub inner: CalibratedNaiveBayes,
}

impl CalibratedNaiveBayesFixed {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x_sizes: Vec<usize>,
        y_size: usize,
        estimation: i32,
        correction_factor: f64,
        utt: UnitTypeTable,
        feature_generator: Rc<dyn FeatureGenerator>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            inner: CalibratedNaiveBayes::new(
                x_sizes,
                y_size,
                estimation,
                correction_factor,
                utt,
                feature_generator,
                name,
            ),
        }
    }

    pub fn from_parts(inner: CalibratedNaiveBayes) -> Self {
        Self { inner }
    }

    pub fn from_xml(
        element: Node<'_, '_>,
        utt: UnitTypeTable,
        name: impl Into<String>,
    ) -> Result<Self> {
        let model = Self {
            inner: CalibratedNaiveBayes::from_xml(element, utt, name)?,
        };
        model.validate_dimensions()?;
        Ok(model)
    }

    pub fn into_inner(self) -> CalibratedNaiveBayes {
        self.inner
    }

    pub fn validate_dimensions(&self) -> Result<()> {
        let nfeatures = self.inner.distributions.len();
        if self.inner.x_sizes.len() != nfeatures {
            return Err(Error::invalid(format!(
                "CalibratedNaiveBayes has {} Xsizes but {nfeatures} feature distributions",
                self.inner.x_sizes.len()
            )));
        }
        if self.inner.y_size == 0 {
            return Err(Error::invalid(
                "CalibratedNaiveBayes has Ysize=0".to_string(),
            ));
        }
        for (feature, size) in self.inner.x_sizes.iter().enumerate() {
            if *size == 0 {
                return Err(Error::invalid(format!(
                    "CalibratedNaiveBayes feature {feature} has Xsize=0"
                )));
            }
            self.inner.distributions[feature].validate_orientation(self.inner.y_size, *size)?;
        }
        if let Some(prior) = &self.inner.prior_distribution {
            check_len(prior.len(), self.inner.y_size, "priorDistribution")?;
        }
        if let Some(selected) = &self.inner.selected_features {
            check_len(selected.len(), nfeatures, "selectedFeatures")?;
        }
        Ok(())
    }

    pub fn predict_distribution_with_correction(
        &self,
        x: &[i32],
        correction: f64,
    ) -> Result<Vec<f64>> {
        self.inner
            .predict_distribution_with_correction(x, correction)
    }

    /// Corrected forward feature selection.
    ///
    /// Uses one balanced fold assignment for every candidate so scores are
    /// comparable, and trains fresh models for each fold so `self` is not left
    /// trained on the last fold. Greedy improvements are accumulated within a
    /// pass instead of only keeping the last improving candidate.
    pub fn feature_selection_by_cross_validation_seeded(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
        nfolds: usize,
        seed: i64,
    ) -> Result<()> {
        let nfeatures = self.inner.distributions.len();
        if nfeatures == 0 {
            self.inner.selected_features = Some(Vec::new());
            return Ok(());
        }
        let all_possible_actions = self.inner.base.all_possible_actions.clone();
        let mut selection = vec![false; nfeatures];
        let mut best_score = self.selection_score(
            x,
            y,
            instances,
            &all_possible_actions,
            &selection,
            nfolds,
            seed,
        )?;
        loop {
            let mut improved = false;
            for feature in 0..nfeatures {
                if selection[feature] {
                    continue;
                }
                let mut candidate = selection.clone();
                candidate[feature] = true;
                let score = self.selection_score(
                    x,
                    y,
                    instances,
                    &all_possible_actions,
                    &candidate,
                    nfolds,
                    seed,
                )?;
                if score > best_score {
                    best_score = score;
                    selection = candidate;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        self.inner.selected_features = Some(selection);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn selection_score(
        &self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
        all_possible_actions: &[UnitAction],
        selection: &[bool],
        nfolds: usize,
        seed: i64,
    ) -> Result<f64> {
        let make_model = || -> Box<dyn BayesianModel> {
            Box::new(self.fresh_with_selection(selection.to_vec()))
        };
        let (accuracy, _) = cross_validation_fixed_with_factory(
            &make_model,
            x,
            y,
            instances,
            all_possible_actions,
            nfolds,
            seed,
        )?;
        Ok(accuracy)
    }

    fn fresh_with_selection(&self, selection: Vec<bool>) -> CalibratedNaiveBayes {
        let mut model = CalibratedNaiveBayes::new(
            self.inner.x_sizes.clone(),
            self.inner.y_size,
            self.inner.estimation_method,
            self.inner.calibration_factor,
            self.inner.base.utt.clone(),
            self.inner.base.feature_generator.clone(),
            self.inner.base.name.clone(),
        );
        model.selected_features = Some(selection);
        model
    }
}

impl BayesianModel for CalibratedNaiveBayesFixed {
    fn base(&self) -> &BayesianModelBase {
        &self.inner.base
    }

    fn clone_box(&self) -> Box<dyn BayesianModel> {
        // Preserve the Java clone contract: a fresh, untrained model with the
        // same hyperparameters.
        Box::new(Self::new(
            self.inner.x_sizes.clone(),
            self.inner.y_size,
            self.inner.estimation_method,
            self.inner.calibration_factor,
            self.inner.base.utt.clone(),
            self.inner.base.feature_generator.clone(),
            self.inner.base.name.clone(),
        ))
    }

    fn clear_training(&mut self) -> Result<()> {
        self.inner.clear_training()?;
        // Java leaves the old prior in place, which makes predictions after
        // clearTraining use a stale distribution.
        self.inner.prior_distribution = None;
        Ok(())
    }

    fn train(&mut self, x: &[Vec<i32>], y: &[usize], instances: &[TrainingInstance]) -> Result<()> {
        if x.len() != y.len() {
            return Err(Error::invalid(format!(
                "train: {} feature rows but {} labels",
                x.len(),
                y.len()
            )));
        }
        self.inner.train(x, y, instances)
    }

    fn calibrate_probabilities(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        // The factor is selected by log-likelihood, which does not depend on
        // tie-breaking. Unlike Java, no RNG is consumed and no dead argmax is
        // computed.
        self.inner.calibrate_probabilities(x, y, instances)
    }

    fn feature_selection_by_cross_validation(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        // Java hardcodes 10 folds even when there are fewer instances, which
        // can leave empty folds. The fixed variant caps the fold count.
        let nfolds = x.len().min(10);
        self.feature_selection_by_cross_validation_seeded(x, y, instances, nfolds, 0)
    }

    fn feature_selection_by_gain_ratio(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        fraction_of_features_to_keep: f64,
    ) -> Result<()> {
        if x.len() != y.len() {
            return Err(Error::invalid(format!(
                "feature selection: {} feature rows but {} labels",
                x.len(),
                y.len()
            )));
        }
        self.inner.selected_features = Some(select_features_by_gain_ratio(
            self.inner.distributions.len(),
            x,
            y,
            fraction_of_features_to_keep,
        )?);
        Ok(())
    }

    fn predict_distribution(&self, x: &[i32], instance: &TrainingInstance) -> Result<Vec<f64>> {
        self.inner.predict_distribution(x, instance)
    }

    fn filter_by_possible_action_indexes(
        &self,
        predicted_distribution: &[f64],
        possible_unit_action_indexes: &[usize],
    ) -> Vec<f64> {
        filter_by_possible_action_indexes_fixed(
            predicted_distribution,
            possible_unit_action_indexes,
        )
        .unwrap_or_else(|_| {
            super::bayesian_model::filter_by_possible_action_indexes(
                predicted_distribution,
                possible_unit_action_indexes,
            )
        })
    }

    fn save(&self, w: &mut XmlWriter) -> Result<()> {
        let Some(prior) = &self.inner.prior_distribution else {
            return Err(Error::invalid(
                "cannot save an untrained CalibratedNaiveBayes: priorDistribution is null (Java NPE)",
            ));
        };
        self.validate_dimensions()?;
        w.open_attrs(
            "CalibratedNaiveBayes",
            &format!(
                "estimationMethod=\"{}\" Ysize=\"{}\" calibrationFactor=\"{}\" nfeatures=\"{}\" featureGenerationClass=\"{}\"",
                self.inner.estimation_method,
                self.inner.y_size,
                model_xml::java_double_to_string(self.inner.calibration_factor),
                self.inner.distributions.len(),
                self.inner.base.feature_generator.name()
            ),
        );
        w.open("Xsizes");
        for value in &self.inner.x_sizes {
            w.raw(&format!("{value} "));
        }
        w.raw("\n");
        w.close("Xsizes");
        w.open("priorDistribution");
        for value in prior {
            w.raw(&format!("{} ", model_xml::java_double_to_string(*value)));
        }
        w.raw("\n");
        w.close("priorDistribution");
        if let Some(selected_features) = &self.inner.selected_features {
            w.open("selectedFeatures");
            for value in selected_features {
                w.raw(&format!("{value} "));
            }
            w.raw("\n");
            w.close("selectedFeatures");
        }
        for distribution in &self.inner.distributions {
            distribution.save(w);
        }
        // Fixed: close with the tag that was opened.
        w.close("CalibratedNaiveBayes");
        Ok(())
    }

    fn load(&mut self, element: Node<'_, '_>) -> Result<()> {
        self.inner.load(element)?;
        self.validate_dimensions()
    }
}

/// Corrected `ActionInterdependenceModel`.
pub struct ActionInterdependenceModelFixed {
    pub inner: ActionInterdependenceModel,
}

impl ActionInterdependenceModelFixed {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x_sizes: Option<Vec<usize>>,
        y_size: usize,
        estimation: i32,
        correction_factor: f64,
        utt: UnitTypeTable,
        feature_generator: Rc<dyn FeatureGenerator>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            inner: ActionInterdependenceModel::new(
                x_sizes,
                y_size,
                estimation,
                correction_factor,
                utt,
                feature_generator,
                name,
            ),
        }
    }

    pub fn from_parts(inner: ActionInterdependenceModel) -> Self {
        Self { inner }
    }

    pub fn from_xml(
        element: Node<'_, '_>,
        utt: UnitTypeTable,
        name: impl Into<String>,
    ) -> Result<Self> {
        let model = Self {
            inner: ActionInterdependenceModel::from_xml(element, utt, name)?,
        };
        model.validate_dimensions()?;
        Ok(model)
    }

    pub fn into_inner(self) -> ActionInterdependenceModel {
        self.inner
    }

    pub fn validate_dimensions(&self) -> Result<()> {
        let x_sizes = self.inner.x_sizes.as_ref().ok_or_else(|| {
            Error::invalid("ActionInterdependenceModel has null Xsizes (Java NPE)")
        })?;
        let distributions = self.inner.distributions.as_ref().ok_or_else(|| {
            Error::invalid("ActionInterdependenceModel has null distributions (Java NPE)")
        })?;
        if x_sizes.len() != distributions.len() {
            return Err(Error::invalid(format!(
                "ActionInterdependenceModel has {} Xsizes but {} feature distributions",
                x_sizes.len(),
                distributions.len()
            )));
        }
        if self.inner.y_size == 0 {
            return Err(Error::invalid(
                "ActionInterdependenceModel has Ysize=0".to_string(),
            ));
        }
        if self.inner.y_type_size != NUMBER_OF_ACTION_TYPES as usize {
            return Err(Error::invalid(format!(
                "ActionInterdependenceModel has YtypeSize={}, expected {}",
                self.inner.y_type_size, NUMBER_OF_ACTION_TYPES
            )));
        }
        for (feature, size) in x_sizes.iter().enumerate() {
            if *size == 0 {
                return Err(Error::invalid(format!(
                    "ActionInterdependenceModel feature {feature} has Xsize=0"
                )));
            }
            distributions[feature].validate_orientation(self.inner.y_size, *size)?;
        }
        if let Some(prior) = &self.inner.prior_distribution {
            check_len(prior.len(), self.inner.y_size, "priorDistribution")?;
        }
        if let Some(selected) = &self.inner.selected_features {
            check_len(selected.len(), x_sizes.len(), "selectedFeatures")?;
        }
        if let Some(counts) = &self.inner.action_allowed_counts_prior {
            check_len(
                counts.len(),
                self.inner.y_size,
                "action_allowed_counts_prior",
            )?;
        }
        if let Some(matrix) = &self.inner.selected_allowed_action_prior {
            check_len(
                matrix.len(),
                self.inner.y_size,
                "selected_action_pairs_prior",
            )?;
            for row in matrix {
                check_len(
                    row.len(),
                    self.inner.y_size,
                    "selected_action_pairs_prior row",
                )?;
            }
        }
        if let Some(counts) = &self.inner.actiontypes_allowed_counts_prior {
            check_len(
                counts.len(),
                self.inner.y_type_size,
                "actiontypes_allowed_counts_prior",
            )?;
        }
        if let Some(matrix) = &self.inner.selected_allowed_actiontype_prior {
            check_len(
                matrix.len(),
                self.inner.y_type_size,
                "selected_allowed_actiontype_prior",
            )?;
            for row in matrix {
                check_len(
                    row.len(),
                    self.inner.y_type_size,
                    "selected_allowed_actiontype_prior row",
                )?;
            }
        }
        if self.inner.all_possible_action_types.len() != self.inner.base.all_possible_actions.len()
        {
            return Err(Error::invalid(
                "all_possible_action_types does not match all_possible_actions".to_string(),
            ));
        }
        Ok(())
    }

    /// Corrected forward feature selection, as in
    /// [`CalibratedNaiveBayesFixed::feature_selection_by_cross_validation_seeded`].
    pub fn feature_selection_by_cross_validation_seeded(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
        nfolds: usize,
        seed: i64,
    ) -> Result<()> {
        let nfeatures = self
            .inner
            .distributions
            .as_ref()
            .map(Vec::len)
            .ok_or_else(|| {
                Error::invalid("ActionInterdependenceModel has null distributions (Java NPE)")
            })?;
        if nfeatures == 0 {
            self.inner.selected_features = Some(Vec::new());
            return Ok(());
        }
        let all_possible_actions = self.inner.base.all_possible_actions.clone();
        let mut selection = vec![false; nfeatures];
        let mut best_score = self.selection_score(
            x,
            y,
            instances,
            &all_possible_actions,
            &selection,
            nfolds,
            seed,
        )?;
        loop {
            let mut improved = false;
            for feature in 0..nfeatures {
                if selection[feature] {
                    continue;
                }
                let mut candidate = selection.clone();
                candidate[feature] = true;
                let score = self.selection_score(
                    x,
                    y,
                    instances,
                    &all_possible_actions,
                    &candidate,
                    nfolds,
                    seed,
                )?;
                if score > best_score {
                    best_score = score;
                    selection = candidate;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        self.inner.selected_features = Some(selection);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn selection_score(
        &self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
        all_possible_actions: &[UnitAction],
        selection: &[bool],
        nfolds: usize,
        seed: i64,
    ) -> Result<f64> {
        let make_model = || -> Box<dyn BayesianModel> {
            Box::new(self.fresh_with_selection(selection.to_vec()))
        };
        let (accuracy, _) = cross_validation_fixed_with_factory(
            &make_model,
            x,
            y,
            instances,
            all_possible_actions,
            nfolds,
            seed,
        )?;
        Ok(accuracy)
    }

    fn fresh_with_selection(&self, selection: Vec<bool>) -> ActionInterdependenceModel {
        let mut model = ActionInterdependenceModel::new(
            self.inner.x_sizes.clone(),
            self.inner.y_size,
            self.inner.estimation_method,
            self.inner.calibration_factor,
            self.inner.base.utt.clone(),
            self.inner.base.feature_generator.clone(),
            self.inner.base.name.clone(),
        );
        model.selected_features = Some(selection);
        model
    }
}

impl BayesianModel for ActionInterdependenceModelFixed {
    fn base(&self) -> &BayesianModelBase {
        &self.inner.base
    }

    fn clone_box(&self) -> Box<dyn BayesianModel> {
        Box::new(Self::new(
            self.inner.x_sizes.clone(),
            self.inner.y_size,
            self.inner.estimation_method,
            self.inner.calibration_factor,
            self.inner.base.utt.clone(),
            self.inner.base.feature_generator.clone(),
            self.inner.base.name.clone(),
        ))
    }

    fn clear_training(&mut self) -> Result<()> {
        self.inner.clear_training()?;
        self.inner.prior_distribution = None;
        Ok(())
    }

    fn train(&mut self, x: &[Vec<i32>], y: &[usize], instances: &[TrainingInstance]) -> Result<()> {
        if x.len() != y.len() || x.len() != instances.len() {
            return Err(Error::invalid(format!(
                "train: {} feature rows, {} labels, {} instances",
                x.len(),
                y.len(),
                instances.len()
            )));
        }
        self.inner.train(x, y, instances)
    }

    fn calibrate_probabilities(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        self.inner.calibrate_probabilities(x, y, instances)
    }

    fn feature_selection_by_cross_validation(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        let nfolds = x.len().min(10);
        self.feature_selection_by_cross_validation_seeded(x, y, instances, nfolds, 0)
    }

    fn feature_selection_by_gain_ratio(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        fraction_of_features_to_keep: f64,
    ) -> Result<()> {
        if x.len() != y.len() {
            return Err(Error::invalid(format!(
                "feature selection: {} feature rows but {} labels",
                x.len(),
                y.len()
            )));
        }
        self.inner.selected_features = Some(select_features_by_gain_ratio(
            self.inner
                .distributions
                .as_ref()
                .map(Vec::len)
                .ok_or_else(|| {
                    Error::invalid("ActionInterdependenceModel has null distributions (Java NPE)")
                })?,
            x,
            y,
            fraction_of_features_to_keep,
        )?);
        Ok(())
    }

    fn predict_distribution(&self, x: &[i32], instance: &TrainingInstance) -> Result<Vec<f64>> {
        self.inner.predict_distribution(x, instance)
    }

    fn filter_by_possible_action_indexes(
        &self,
        predicted_distribution: &[f64],
        possible_unit_action_indexes: &[usize],
    ) -> Vec<f64> {
        filter_by_possible_action_indexes_fixed(
            predicted_distribution,
            possible_unit_action_indexes,
        )
        .unwrap_or_else(|_| {
            super::bayesian_model::filter_by_possible_action_indexes(
                predicted_distribution,
                possible_unit_action_indexes,
            )
        })
    }

    fn save(&self, w: &mut XmlWriter) -> Result<()> {
        self.validate_dimensions()?;
        self.inner.save(w)
    }

    fn load(&mut self, element: Node<'_, '_>) -> Result<()> {
        self.inner.load(element)?;
        self.validate_dimensions()
    }
}

/// Corrected `BayesianModelByUnitTypeWithDefaultModel`.
///
/// The only behavioural change is that `clear_training` on a fresh wrapper
/// creates the default model from the template and clears it, instead of
/// reporting the Java null-pointer path as an error. The wrapper still uses the
/// deterministic `BTreeMap` ordering of the faithful port.
pub struct BayesianModelByUnitTypeWithDefaultModelFixed {
    pub inner: BayesianModelByUnitTypeWithDefaultModel,
}

impl BayesianModelByUnitTypeWithDefaultModelFixed {
    pub fn new(
        utt: UnitTypeTable,
        template_model: Box<dyn BayesianModel>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            inner: BayesianModelByUnitTypeWithDefaultModel::new(utt, template_model, name),
        }
    }

    pub fn from_xml(
        element: Node<'_, '_>,
        utt: UnitTypeTable,
        template_model: Box<dyn BayesianModel>,
        name: impl Into<String>,
    ) -> Result<Self> {
        Ok(Self {
            inner: BayesianModelByUnitTypeWithDefaultModel::from_xml(
                element,
                utt,
                template_model,
                name,
            )?,
        })
    }

    pub fn into_inner(self) -> BayesianModelByUnitTypeWithDefaultModel {
        self.inner
    }

    /// Ensure a default model exists, creating one from the template when the
    /// wrapper is fresh.
    pub fn ensure_default_model(&mut self) -> &mut Box<dyn BayesianModel> {
        if self.inner.default_model.is_none() {
            self.inner.default_model = Some(self.inner.template_model.clone_box());
        }
        self.inner.default_model.as_mut().unwrap()
    }
}

impl BayesianModel for BayesianModelByUnitTypeWithDefaultModelFixed {
    fn base(&self) -> &BayesianModelBase {
        &self.inner.base
    }

    fn clone_box(&self) -> Box<dyn BayesianModel> {
        Box::new(Self::new(
            self.inner.base.utt.clone(),
            self.inner.template_model.clone_box(),
            self.inner.base.name.clone(),
        ))
    }

    fn clear_training(&mut self) -> Result<()> {
        for model in self.inner.unit_models.values_mut() {
            model.clear_training()?;
        }
        self.ensure_default_model().clear_training()
    }

    fn train(&mut self, x: &[Vec<i32>], y: &[usize], instances: &[TrainingInstance]) -> Result<()> {
        self.inner.train(x, y, instances)
    }

    fn calibrate_probabilities(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        self.inner.calibrate_probabilities(x, y, instances)
    }

    fn feature_selection_by_cross_validation(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        self.inner
            .feature_selection_by_cross_validation(x, y, instances)
    }

    fn feature_selection_by_gain_ratio(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        fraction_of_features_to_keep: f64,
    ) -> Result<()> {
        self.inner
            .feature_selection_by_gain_ratio(x, y, fraction_of_features_to_keep)
    }

    fn predict_distribution(&self, x: &[i32], instance: &TrainingInstance) -> Result<Vec<f64>> {
        self.inner.predict_distribution(x, instance)
    }

    fn save(&self, w: &mut XmlWriter) -> Result<()> {
        self.inner.save(w)
    }

    fn load(&mut self, element: Node<'_, '_>) -> Result<()> {
        self.inner.load(element)
    }
}

/// Adapts any [`BayesianModel`] to the `UnitActionProbabilityDistribution`
/// interface used by `InformedNaiveMCTS` and the other stochastic search AIs.
///
/// This makes the corrected models usable as a tree-policy bias and provides a
/// model-backed AI path without adding a new AI family.
pub struct BayesianModelDistribution {
    model: Rc<dyn BayesianModel>,
    name: &'static str,
}

impl BayesianModelDistribution {
    pub fn new(model: Box<dyn BayesianModel>) -> Self {
        Self {
            model: Rc::from(model),
            name: "BayesianModelDistribution",
        }
    }

    pub fn with_name(model: Box<dyn BayesianModel>, name: &'static str) -> Self {
        Self {
            model: Rc::from(model),
            name,
        }
    }

    pub fn model(&self) -> &dyn BayesianModel {
        &*self.model
    }
}

impl UnitActionProbabilityDistribution for BayesianModelDistribution {
    fn predict_distribution(
        &self,
        unit: &Unit,
        gs: &GameState,
        actions: &[UnitAction],
    ) -> Result<Vec<f64>> {
        if actions.is_empty() {
            return Err(Error::invalid(
                "no actions to distribute for this unit".to_string(),
            ));
        }
        self.model
            .predict_distribution_for_actions(unit, gs, actions)
    }

    fn clone_box(&self) -> Box<dyn UnitActionProbabilityDistribution> {
        Box::new(Self {
            model: Rc::clone(&self.model),
            name: self.name,
        })
    }

    fn name(&self) -> &'static str {
        self.name
    }
}
