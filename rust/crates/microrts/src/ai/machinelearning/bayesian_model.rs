//! `BayesianModel` base class and the fixed unit-action label set.

use std::rc::Rc;

use crate::action::{
    UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT, DIRECTION_UP, TYPE_HARVEST,
    TYPE_MOVE, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};
use crate::xml::XmlWriter;
use roxmltree::Node;

use super::featuregeneration::{relative_action, FeatureGenerator, TrainingInstance};

pub const ESTIMATION_COUNTS: i32 = 1;
pub const ESTIMATION_LAPLACE: i32 = 2;
pub const LAPLACE_BETA: f64 = 1.0;

/// The fields shared by every Bayesian model (`BayesianModel` in Java).
pub struct BayesianModelBase {
    pub utt: UnitTypeTable,
    pub all_possible_actions: Vec<UnitAction>,
    pub feature_generator: Rc<dyn FeatureGenerator>,
    pub name: String,
}

impl BayesianModelBase {
    pub fn new(
        utt: UnitTypeTable,
        feature_generator: Rc<dyn FeatureGenerator>,
        name: impl Into<String>,
    ) -> Self {
        let all_possible_actions = generate_all_possible_unit_actions(&utt);
        Self {
            utt,
            all_possible_actions,
            feature_generator,
            name: name.into(),
        }
    }
}

/// Rust equivalent of the abstract `BayesianModel` class.
///
/// Methods that Java declares abstract are required here. Calibration has a
/// no-op default, matching `BayesianModel.calibrateProbabilities`.
pub trait BayesianModel {
    fn base(&self) -> &BayesianModelBase;

    fn all_possible_actions(&self) -> &[UnitAction] {
        &self.base().all_possible_actions
    }

    fn feature_generator(&self) -> Rc<dyn FeatureGenerator> {
        Rc::clone(&self.base().feature_generator)
    }

    fn name(&self) -> &str {
        &self.base().name
    }

    fn clone_box(&self) -> Box<dyn BayesianModel>;

    fn clear_training(&mut self) -> Result<()>;

    fn train(&mut self, x: &[Vec<i32>], y: &[usize], instances: &[TrainingInstance]) -> Result<()>;

    fn calibrate_probabilities(
        &mut self,
        _x: &[Vec<i32>],
        _y: &[usize],
        _instances: &[TrainingInstance],
    ) -> Result<()> {
        // BayesianModel.calibrateProbabilities is empty.
        Ok(())
    }

    fn feature_selection_by_cross_validation(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()>;

    fn feature_selection_by_gain_ratio(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        fraction_of_features_to_keep: f64,
    ) -> Result<()>;

    fn predict_distribution(&self, x: &[i32], instance: &TrainingInstance) -> Result<Vec<f64>>;

    fn save(&self, w: &mut XmlWriter) -> Result<()>;
    fn load(&mut self, element: Node<'_, '_>) -> Result<()>;

    /// Equivalent to `BayesianModel.predictDistribution(Unit, GameState)`.
    fn predict_distribution_for_unit(&self, unit: &Unit, gs: &GameState) -> Result<Vec<f64>> {
        let instance = TrainingInstance::new(gs.clone(), unit.slot, None);
        if instance.unit().is_none() {
            return Err(Error::invalid(format!(
                "unit slot {} not found in game state",
                unit.slot
            )));
        }
        let x = self.feature_generator().generate_features(&instance);
        self.predict_distribution(&x, &instance)
    }

    /// Equivalent to `BayesianModel.predictDistribution(Unit, GameState, List)`.
    fn predict_distribution_for_actions(
        &self,
        unit: &Unit,
        gs: &GameState,
        actions: &[UnitAction],
    ) -> Result<Vec<f64>> {
        let distribution = self.predict_distribution_for_unit(unit, gs)?;
        filter_by_possible_actions(&distribution, self.all_possible_actions(), unit, actions)
    }

    /// Equivalent to `BayesianModel.predictMax` (ties favour the lowest index).
    fn predict_max(&self, x: &[i32], instance: &TrainingInstance) -> Result<usize> {
        let distribution = self.predict_distribution(x, instance)?;
        if distribution.is_empty() {
            // Java would index d[0] in the loop initializer only for length > 1;
            // it returns 0 for an empty array.
            return Ok(0);
        }
        let mut argmax = 0;
        for (index, value) in distribution.iter().enumerate().skip(1) {
            if *value > distribution[argmax] {
                argmax = index;
            }
        }
        Ok(argmax)
    }

    /// Equivalent to `BayesianModel.predictSample`.
    ///
    /// Java uses the static `Sampler.generator`; an explicit RNG is required
    /// here so callers can make runs reproducible.
    fn predict_sample(
        &self,
        x: &[i32],
        instance: &TrainingInstance,
        rng: &mut JavaRandom,
    ) -> Result<usize> {
        let distribution = self.predict_distribution(x, instance)?;
        weighted_sample(rng, &distribution)
    }

    fn filter_by_possible_action_indexes(
        &self,
        predicted_distribution: &[f64],
        possible_unit_action_indexes: &[usize],
    ) -> Vec<f64> {
        filter_by_possible_action_indexes(predicted_distribution, possible_unit_action_indexes)
    }

    fn filter_by_possible_actions(
        &self,
        distribution: &[f64],
        unit: &Unit,
        actions: &[UnitAction],
    ) -> Result<Vec<f64>> {
        filter_by_possible_actions(distribution, self.all_possible_actions(), unit, actions)
    }

    fn to_xml_string(&self) -> Result<String> {
        let mut writer = XmlWriter::new();
        self.save(&mut writer)?;
        Ok(writer.into_string())
    }
}

/// Equivalent to `BayesianModel.filterByPossibleActionIndexes`.
///
/// As in Java, a zero accumulated mass produces NaNs rather than an error.
pub fn filter_by_possible_action_indexes(
    predicted_distribution: &[f64],
    possible_unit_action_indexes: &[usize],
) -> Vec<f64> {
    let mut accum = 0.0;
    for (index, value) in predicted_distribution.iter().enumerate() {
        if possible_unit_action_indexes.contains(&index) {
            accum += value;
        }
    }
    predicted_distribution
        .iter()
        .enumerate()
        .map(|(index, value)| {
            if possible_unit_action_indexes.contains(&index) {
                value / accum
            } else {
                0.0
            }
        })
        .collect()
}

/// Equivalent to `BayesianModel.filterByPossibleActions`.
///
/// Attack-location actions are converted to relative coordinates before the
/// lookup. Java would index `d[-1]` for an unknown action; Rust reports it.
pub fn filter_by_possible_actions(
    distribution: &[f64],
    all_possible_actions: &[UnitAction],
    unit: &Unit,
    actions: &[UnitAction],
) -> Result<Vec<f64>> {
    let mut filtered = Vec::with_capacity(actions.len());
    let mut total = 0.0;
    for action in actions {
        let relative = relative_action(unit, action);
        let index = all_possible_actions
            .iter()
            .position(|candidate| candidate == &relative)
            .ok_or_else(|| Error::invalid(format!("unknown action: {relative}")))?;
        let value = distribution.get(index).copied().ok_or_else(|| {
            Error::invalid(format!(
                "distribution has {} entries, action index is {index}",
                distribution.len()
            ))
        })?;
        filtered.push(value);
        total += value;
    }
    if total > 0.0 {
        for value in &mut filtered {
            *value /= total;
        }
    } else {
        let uniform = 1.0 / actions.len() as f64;
        filtered.fill(uniform);
    }
    Ok(filtered)
}

/// Equivalent to `BayesianModel.generateAllPossibleUnitActions`.
pub fn generate_all_possible_unit_actions(utt: &UnitTypeTable) -> Vec<UnitAction> {
    let mut actions = Vec::new();
    let mut max_attack_range = 1;
    for unit_type in &utt.unit_types {
        if unit_type.attack_range > max_attack_range {
            max_attack_range = unit_type.attack_range;
        }
    }

    actions.push(UnitAction::none(10));
    for direction in [
        DIRECTION_UP,
        DIRECTION_RIGHT,
        DIRECTION_DOWN,
        DIRECTION_LEFT,
    ] {
        actions.push(UnitAction::with_parameter(TYPE_MOVE, direction));
    }
    for direction in [
        DIRECTION_UP,
        DIRECTION_RIGHT,
        DIRECTION_DOWN,
        DIRECTION_LEFT,
    ] {
        actions.push(UnitAction::with_parameter(TYPE_HARVEST, direction));
    }
    for direction in [
        DIRECTION_UP,
        DIRECTION_RIGHT,
        DIRECTION_DOWN,
        DIRECTION_LEFT,
    ] {
        actions.push(UnitAction::with_parameter(TYPE_RETURN, direction));
    }
    for direction in [
        DIRECTION_UP,
        DIRECTION_RIGHT,
        DIRECTION_DOWN,
        DIRECTION_LEFT,
    ] {
        for (type_id, unit_type) in utt.unit_types.iter().enumerate() {
            if !unit_type.produced_by.is_empty() {
                actions.push(UnitAction::with_unit_type(TYPE_PRODUCE, direction, type_id));
            }
        }
    }
    for ox in -max_attack_range..=max_attack_range {
        for oy in -max_attack_range..=max_attack_range {
            let distance = ox * ox + oy * oy;
            if distance > 0 && distance <= max_attack_range * max_attack_range {
                actions.push(UnitAction::attack_location(ox, oy));
            }
        }
    }
    actions
}

fn weighted_sample(rng: &mut JavaRandom, distribution: &[f64]) -> Result<usize> {
    let total: f64 = distribution.iter().sum();
    if total == 0.0 {
        if distribution.is_empty() {
            return Err(Error::invalid("cannot sample from an empty distribution"));
        }
        return Ok(rng.next_int(distribution.len() as i32) as usize);
    }
    let target = rng.next_double() * total;
    let mut accum = 0.0;
    for (index, value) in distribution.iter().enumerate() {
        accum += value;
        if accum >= target {
            return Ok(index);
        }
    }
    Err(Error::invalid(
        "Sampler.weighted: input distribution exhausted",
    ))
}
