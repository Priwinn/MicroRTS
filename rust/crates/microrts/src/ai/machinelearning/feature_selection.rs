//! Feature ranking and cross-validation (`ai.machinelearning.bayes.FeatureSelection`).

use std::cmp::Ordering;

use crate::action::UnitAction;
use crate::error::{Error, Result};
use crate::rng::JavaRandom;

use super::bayesian_model::{filter_by_possible_action_indexes, BayesianModel};
use super::featuregeneration::{relative_action, TrainingInstance};

/// Java `Double.compare`, including its NaN and signed-zero ordering.
pub fn java_double_compare(a: f64, b: f64) -> Ordering {
    if a < b {
        return Ordering::Less;
    }
    if a > b {
        return Ordering::Greater;
    }
    // Java doubleToLongBits canonicalizes all NaNs to 0x7ff8000000000000.
    let a_bits = if a.is_nan() {
        0x7ff8_0000_0000_0000u64
    } else {
        a.to_bits()
    };
    let b_bits = if b.is_nan() {
        0x7ff8_0000_0000_0000u64
    } else {
        b.to_bits()
    };
    (a_bits as i64).cmp(&(b_bits as i64))
}

/// Java `FeatureSelection.featureSetCrossValidationAccuracy`.
///
/// The Java method builds the reduced feature matrix and then passes the
/// original `X_l` to `crossValidation`. The dead computation is preserved.
pub fn feature_set_cross_validation_accuracy(
    model: &mut dyn BayesianModel,
    x: &[Vec<i32>],
    y: &[usize],
    instances: &[TrainingInstance],
    all_possible_actions: &[UnitAction],
    features: &[usize],
) -> Result<f64> {
    let mut x_reduced_l = Vec::with_capacity(x.len());
    for row in x {
        let mut reduced = Vec::with_capacity(features.len());
        for feature in features {
            reduced.push(
                *row.get(*feature).ok_or_else(|| {
                    Error::invalid(format!("feature index {feature} out of range"))
                })?,
            );
        }
        x_reduced_l.push(reduced);
    }
    let _ = x_reduced_l; // populated but never used (Java TODO)
    let mut rng = JavaRandom::new(0);
    let (accuracy, _) =
        cross_validation(model, x, y, instances, all_possible_actions, 10, &mut rng)?;
    Ok(accuracy)
}

/// Java `FeatureSelection.entropy`.
pub fn entropy(values: &[usize], n_values: usize) -> Result<f64> {
    let mut histogram = vec![0usize; n_values];
    let mut total = 0.0;
    for value in values {
        let count = histogram.get_mut(*value).ok_or_else(|| {
            Error::invalid(format!(
                "value {value} out of range for {n_values}-value histogram"
            ))
        })?;
        *count += 1;
        total += 1.0;
    }
    let mut h = 0.0;
    for count in histogram {
        if count > 0 {
            let p = count as f64 / total;
            h += -p * p.ln() / std::f64::consts::LN_2;
        }
    }
    Ok(h)
}

/// Java `FeatureSelection.featureGainRatio`.
pub fn feature_gain_ratio(x: &[Vec<i32>], y: &[usize], feature: usize) -> Result<f64> {
    let mut n_x_values = 0usize;
    let mut n_y_values = 0usize;
    for (row, label) in x.iter().zip(y) {
        let value = *row
            .get(feature)
            .ok_or_else(|| Error::invalid(format!("feature index {feature} out of range")))?;
        if value < 0 {
            return Err(Error::invalid(format!("negative feature value {value}")));
        }
        n_x_values = n_x_values.max(value as usize + 1);
        n_y_values = n_y_values.max(*label + 1);
    }

    let mut x_distribution = vec![0usize; n_x_values];
    let mut y_x_distributions: Vec<Vec<usize>> = vec![Vec::new(); n_x_values];
    for (row, label) in x.iter().zip(y) {
        let value = row[feature] as usize;
        x_distribution[value] += 1;
        y_x_distributions[value].push(*label);
    }

    let h = entropy(y, n_y_values)?;
    let mut h_x = vec![0.0; n_x_values];
    for (index, distribution) in x_distribution.iter().enumerate() {
        if *distribution > 0 {
            h_x[index] = entropy(&y_x_distributions[index], n_y_values)?;
        }
    }

    let mut information_gain = h;
    let mut intrinsic_value = 0.0;
    for (index, count) in x_distribution.iter().enumerate() {
        let x_ratio = *count as f64 / x.len() as f64;
        information_gain -= x_ratio * h_x[index];
        if *count > 0 {
            intrinsic_value -= x_ratio * x_ratio.ln() / std::f64::consts::LN_2;
        }
    }

    if intrinsic_value > 0.0 {
        Ok(information_gain / intrinsic_value)
    } else {
        Ok(0.0)
    }
}

/// Shared implementation of the two identical `featureSelectionByGainRatio`
/// methods. Java compares `i < fraction*nfeatures` with an `int` loop variable,
/// which keeps `ceil(fraction*nfeatures)` features; that behaviour is preserved.
pub(crate) fn select_features_by_gain_ratio(
    nfeatures: usize,
    x: &[Vec<i32>],
    y: &[usize],
    fraction_of_features_to_keep: f64,
) -> Result<Vec<bool>> {
    let mut feature_indexes: Vec<usize> = (0..nfeatures).collect();
    let mut feature_gr = Vec::with_capacity(nfeatures);
    for feature in 0..nfeatures {
        feature_gr.push(feature_gain_ratio(x, y, feature)?);
    }
    feature_indexes.sort_by(|a, b| java_double_compare(feature_gr[*b], feature_gr[*a]));

    let mut selected = vec![false; nfeatures];
    let limit = fraction_of_features_to_keep * nfeatures as f64;
    let mut index = 0usize;
    while (index as f64) < limit {
        let feature = *feature_indexes.get(index).ok_or_else(|| {
            Error::invalid(format!(
                "fraction {fraction_of_features_to_keep} selects more than {nfeatures} features"
            ))
        })?;
        selected[feature] = true;
        index += 1;
    }
    Ok(selected)
}

/// Java `FeatureSelection.crossValidation`.
///
/// Returns `(accuracy, average log-likelihood)`. The model is left trained on
/// the last fold's training set, as in Java. `rng` replaces Java's unseeded
/// `new Random()` so callers can reproduce the fold assignment.
pub fn cross_validation(
    model: &mut dyn BayesianModel,
    x: &[Vec<i32>],
    y: &[usize],
    instances: &[TrainingInstance],
    all_possible_actions: &[UnitAction],
    nfolds: usize,
    rng: &mut JavaRandom,
) -> Result<(f64, f64)> {
    if nfolds == 0 {
        return Err(Error::invalid("cross-validation needs at least one fold"));
    }
    if nfolds > i32::MAX as usize {
        return Err(Error::invalid("too many cross-validation folds"));
    }
    if x.len() != y.len() || x.len() != instances.len() {
        return Err(Error::invalid(format!(
            "cross-validation data sizes differ: x={}, y={}, instances={}",
            x.len(),
            y.len(),
            instances.len()
        )));
    }
    let nfeatures = x
        .first()
        .ok_or_else(|| Error::invalid("cross-validation needs at least one instance"))?
        .len();
    let unit_types = instances
        .first()
        .ok_or_else(|| Error::invalid("cross-validation needs at least one instance"))?
        .gs
        .utt()
        .unit_types
        .len();

    // Java computes and then never uses Xsizes/Ysize. The bounds validation is
    // still useful so malformed rows fail here rather than mid-fold.
    for row in x {
        if row.len() < nfeatures {
            return Err(Error::invalid(
                "cross-validation feature rows have inconsistent lengths",
            ));
        }
    }

    let mut folds: Vec<Vec<usize>> = vec![Vec::new(); nfolds];
    for index in 0..x.len() {
        let fold = rng.next_int(nfolds as i32) as usize;
        folds[fold].push(index);
    }

    let mut correct_per_unit = vec![0.0; unit_types];
    let mut total_per_unit = vec![0.0; unit_types];
    let mut loglikelihood_per_unit = vec![0.0; unit_types];

    for fold in 0..nfolds {
        let mut x_training = Vec::new();
        let mut y_training = Vec::new();
        let mut i_training = Vec::new();
        let mut x_test = Vec::new();
        let mut y_test = Vec::new();
        let mut i_test = Vec::new();
        for (index, indexes) in folds.iter().enumerate() {
            if index == fold {
                for idx in indexes {
                    x_test.push(x[*idx].clone());
                    y_test.push(y[*idx]);
                    i_test.push(instances[*idx].clone());
                }
            } else {
                for idx in indexes {
                    x_training.push(x[*idx].clone());
                    y_training.push(y[*idx]);
                    i_training.push(instances[*idx].clone());
                }
            }
        }

        model.clear_training()?;
        model.train(&x_training, &y_training, &i_training)?;

        let mut fold_correct_per_unit = vec![0.0; unit_types];
        let mut fold_total_per_unit = vec![0.0; unit_types];
        let mut fold_loglikelihood_per_unit = vec![0.0; unit_types];

        for index in 0..x_test.len() {
            let instance = &i_test[index];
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

            let predicted_distribution = model.predict_distribution(&x_test[index], instance)?;
            let predicted_distribution =
                filter_by_possible_action_indexes(&predicted_distribution, &possible_indexes);
            let actual_y = y_test[index];
            if !possible_indexes.contains(&actual_y) {
                // Java prints a warning and skips the instance.
                continue;
            }
            let mut predicted_y = *possible_indexes
                .first()
                .ok_or_else(|| Error::invalid("possible action list is empty"))?;
            for idx in possible_indexes.iter().skip(1) {
                let candidate = *predicted_distribution
                    .get(*idx)
                    .ok_or_else(|| Error::invalid("prediction shorter than action index"))?;
                let current = *predicted_distribution
                    .get(predicted_y)
                    .ok_or_else(|| Error::invalid("prediction shorter than action index"))?;
                if candidate > current {
                    predicted_y = *idx;
                }
            }

            if predicted_y == actual_y {
                fold_correct_per_unit[unit.type_id] += 1.0;
            }
            fold_total_per_unit[unit.type_id] += 1.0;
            let probability = *predicted_distribution
                .get(actual_y)
                .ok_or_else(|| Error::invalid("prediction shorter than actual action index"))?;
            let loglikelihood = probability.ln();
            if loglikelihood.is_infinite() {
                // Java prints diagnostics and calls System.exit(1).
                return Err(Error::invalid(
                    "cross-validation produced a zero-probability observed action",
                ));
            }
            fold_loglikelihood_per_unit[unit.type_id] += loglikelihood;
        }

        for index in 0..unit_types {
            correct_per_unit[index] += fold_correct_per_unit[index];
            total_per_unit[index] += fold_total_per_unit[index];
            loglikelihood_per_unit[index] += fold_loglikelihood_per_unit[index];
        }
    }

    let correct: f64 = correct_per_unit.iter().sum();
    let total: f64 = total_per_unit.iter().sum();
    let loglikelihood: f64 = loglikelihood_per_unit.iter().sum();
    Ok((correct / total, loglikelihood / total))
}

/// Convenience wrapper around [`cross_validation`] with a fixed seed.
pub fn cross_validation_seeded(
    model: &mut dyn BayesianModel,
    x: &[Vec<i32>],
    y: &[usize],
    instances: &[TrainingInstance],
    all_possible_actions: &[UnitAction],
    nfolds: usize,
    seed: i64,
) -> Result<(f64, f64)> {
    let mut rng = JavaRandom::new(seed);
    cross_validation(
        model,
        x,
        y,
        instances,
        all_possible_actions,
        nfolds,
        &mut rng,
    )
}
