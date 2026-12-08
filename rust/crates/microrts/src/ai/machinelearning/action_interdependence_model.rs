//! `ActionInterdependenceModel`
//! (`ai.machinelearning.bayes.ActionInterdependenceModel`).
//!
//! Java's source comment calls this a "WRONG NaiveBayes equation"; the model
//! multiplies the legal-action prior, per-feature conditionals, and
//! action-type-interdependence terms exactly as written.

use std::rc::Rc;

use crate::action::NUMBER_OF_ACTION_TYPES;
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::units::UnitTypeTable;
use crate::xml::{self, XmlWriter};
use roxmltree::Node;

use super::bayesian_model::{
    filter_by_possible_action_indexes, BayesianModel, BayesianModelBase, ESTIMATION_COUNTS,
    LAPLACE_BETA,
};
use super::discrete_cpd::DiscreteCPD;
use super::feature_selection::{cross_validation, select_features_by_gain_ratio};
use super::featuregeneration::{FeatureGenerator, FeatureGeneratorEmpty, TrainingInstance};
use super::model_xml;

pub struct ActionInterdependenceModel {
    pub base: BayesianModelBase,
    pub estimation_method: i32,
    pub calibration_factor: f64,
    pub prior_distribution: Option<Vec<f64>>,
    pub distributions: Option<Vec<DiscreteCPD>>,
    pub selected_features: Option<Vec<bool>>,
    pub y_size: usize,
    pub y_type_size: usize,
    pub x_sizes: Option<Vec<usize>>,
    pub action_allowed_counts_prior: Option<Vec<i32>>,
    pub selected_allowed_action_prior: Option<Vec<Vec<i32>>>,
    pub all_possible_action_types: Vec<usize>,
    pub actiontypes_allowed_counts_prior: Option<Vec<i32>>,
    pub selected_allowed_actiontype_prior: Option<Vec<Vec<i32>>>,
    /// Java field, always false: no public code path enables it.
    pub consider_individual_actions: bool,
    /// Java field, always true: it is not persisted, so loading restores true.
    pub consider_action_types: bool,
}

impl ActionInterdependenceModel {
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
        let base = BayesianModelBase::new(utt, feature_generator, name);
        let all_possible_action_types = base
            .all_possible_actions
            .iter()
            .map(|action| action.get_type() as usize)
            .collect();
        let distributions = x_sizes.as_ref().map(|sizes| {
            sizes
                .iter()
                .map(|size| DiscreteCPD::new(y_size, *size))
                .collect()
        });
        Self {
            base,
            estimation_method: estimation,
            calibration_factor: correction_factor,
            prior_distribution: None,
            distributions,
            selected_features: None,
            y_size,
            y_type_size: NUMBER_OF_ACTION_TYPES as usize,
            x_sizes,
            action_allowed_counts_prior: None,
            selected_allowed_action_prior: None,
            all_possible_action_types,
            actiontypes_allowed_counts_prior: None,
            selected_allowed_actiontype_prior: None,
            consider_individual_actions: false,
            consider_action_types: true,
        }
    }

    pub fn from_xml(
        element: Node<'_, '_>,
        utt: UnitTypeTable,
        name: impl Into<String>,
    ) -> Result<Self> {
        let mut model = Self::new(
            None,
            0,
            ESTIMATION_COUNTS,
            0.0,
            utt,
            Rc::new(FeatureGeneratorEmpty),
            name,
        );
        model.load(element)?;
        Ok(model)
    }

    fn feature_n_count(&self) -> Result<usize> {
        self.distributions.as_ref().map(Vec::len).ok_or_else(|| {
            Error::invalid("ActionInterdependenceModel has null distributions (Java NPE)")
        })
    }

    fn check_selected_feature(&self, index: usize) -> Result<bool> {
        match &self.selected_features {
            Some(selected) => selected.get(index).copied().ok_or_else(|| {
                Error::invalid(format!(
                    "selectedFeatures has {} entries, feature index is {index}",
                    selected.len()
                ))
            }),
            None => Ok(true),
        }
    }
}

impl BayesianModel for ActionInterdependenceModel {
    fn base(&self) -> &BayesianModelBase {
        &self.base
    }

    fn clone_box(&self) -> Box<dyn BayesianModel> {
        Box::new(Self::new(
            self.x_sizes.clone(),
            self.y_size,
            self.estimation_method,
            self.calibration_factor,
            self.base.utt.clone(),
            self.base.feature_generator.clone(),
            self.base.name.clone(),
        ))
    }

    fn clear_training(&mut self) -> Result<()> {
        self.action_allowed_counts_prior = None;
        self.selected_allowed_action_prior = None;
        self.actiontypes_allowed_counts_prior = None;
        self.selected_allowed_actiontype_prior = None;
        self.distributions = self.x_sizes.as_ref().map(|sizes| {
            sizes
                .iter()
                .map(|size| DiscreteCPD::new(self.y_size, *size))
                .collect()
        });
        // Java leaves prior_distribution untouched here.
        Ok(())
    }

    fn train(&mut self, x: &[Vec<i32>], y: &[usize], instances: &[TrainingInstance]) -> Result<()> {
        if y.len() < x.len() || instances.len() < x.len() {
            return Err(Error::invalid(
                "ActionInterdependenceModel.train: data sizes do not match",
            ));
        }
        let nfeatures = self.feature_n_count()?;
        let all_possible_actions = self.base.all_possible_actions.clone();
        let all_possible_action_types = self.all_possible_action_types.clone();
        let mut prior = vec![0.0; self.y_size];
        let mut action_allowed_counts = vec![0; self.y_size];
        let mut selected_allowed_action = vec![vec![0; self.y_size]; self.y_size];
        let mut actiontypes_allowed_counts = vec![0; self.y_type_size];
        let mut selected_allowed_actiontype = vec![vec![0; self.y_type_size]; self.y_type_size];

        for index in 0..x.len() {
            let row = &x[index];
            if row.len() < nfeatures {
                return Err(Error::invalid(format!(
                    "train: row {index} has {} features, expected at least {nfeatures}",
                    row.len()
                )));
            }
            let label = y[index];
            if label >= self.y_size || label >= all_possible_action_types.len() {
                return Err(Error::invalid(format!(
                    "train: label {label} out of range for Ysize {} / {} actions",
                    self.y_size,
                    all_possible_action_types.len()
                )));
            }
            prior[label] += 1.0;
            for feature in 0..nfeatures {
                let value = row[feature];
                if value < 0 {
                    return Err(Error::invalid(format!(
                        "train: negative feature value {value}"
                    )));
                }
                let value = value as usize;
                let distributions = self
                    .distributions
                    .as_mut()
                    .ok_or_else(|| Error::invalid("null distributions"))?;
                if value >= distributions[feature].y_values {
                    return Err(Error::invalid(format!(
                        "train: feature {feature} value {value} out of range for Xsize {}",
                        distributions[feature].y_values
                    )));
                }
                if label >= distributions[feature].x_values {
                    return Err(Error::invalid(format!(
                        "train: label {label} out of range for CPD Ysize {}",
                        distributions[feature].x_values
                    )));
                }
                distributions[feature].add_observation(label, value);
            }

            let legal = instances[index].possible_action_indexes(&all_possible_actions)?;
            for selected in &legal {
                if *selected >= self.y_size {
                    return Err(Error::invalid(format!(
                        "train: legal action index {selected} out of range for Ysize {}",
                        self.y_size
                    )));
                }
                action_allowed_counts[*selected] += 1;
                if *selected == label {
                    for allowed in &legal {
                        if *allowed >= self.y_size {
                            return Err(Error::invalid(format!(
                                "train: legal action index {allowed} out of range for Ysize {}",
                                self.y_size
                            )));
                        }
                        selected_allowed_action[*selected][*allowed] += 1;
                    }
                }
            }

            let mut legal_types = Vec::new();
            for selected in &legal {
                let action_type = all_possible_action_types[*selected];
                if action_type >= self.y_type_size {
                    return Err(Error::invalid(format!(
                        "train: action type {action_type} out of range for YtypeSize {}",
                        self.y_type_size
                    )));
                }
                if !legal_types.contains(&action_type) {
                    legal_types.push(action_type);
                }
            }
            let label_type = all_possible_action_types[label];
            for selected_type in &legal_types {
                actiontypes_allowed_counts[*selected_type] += 1;
                if *selected_type == label_type {
                    for allowed_type in &legal_types {
                        selected_allowed_actiontype[*selected_type][*allowed_type] += 1;
                    }
                }
            }
        }

        if self.estimation_method == ESTIMATION_COUNTS {
            for value in &mut prior {
                *value /= x.len() as f64;
            }
        } else {
            for value in &mut prior {
                *value = (*value + 1.0) / (x.len() as f64 + self.y_size as f64);
            }
        }

        self.prior_distribution = Some(prior);
        self.action_allowed_counts_prior = Some(action_allowed_counts);
        self.selected_allowed_action_prior = Some(selected_allowed_action);
        self.actiontypes_allowed_counts_prior = Some(actiontypes_allowed_counts);
        self.selected_allowed_actiontype_prior = Some(selected_allowed_actiontype);
        Ok(())
    }

    fn calibrate_probabilities(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        if y.len() < x.len() || instances.len() < x.len() {
            return Err(Error::invalid(
                "calibrateProbabilities: data sizes do not match",
            ));
        }
        let mut best_c = 0.0;
        let mut best_loglikelihood = f64::NEG_INFINITY;
        let mut c = 0.0;
        while c <= 1.05 {
            self.calibration_factor = c;
            let mut loglikelihood = 0.0;
            for index in 0..x.len() {
                let instance = &instances[index];
                let possible_indexes =
                    instance.possible_action_indexes(self.all_possible_actions())?;
                if possible_indexes.len() <= 1 {
                    continue;
                }
                let predicted_distribution = self.predict_distribution(&x[index], instance)?;
                let predicted_distribution =
                    filter_by_possible_action_indexes(&predicted_distribution, &possible_indexes);
                let actual_y = y[index];
                if !possible_indexes.contains(&actual_y) {
                    continue;
                }
                // Java also computes a predicted argmax here but never uses it.
                let probability = *predicted_distribution.get(actual_y).ok_or_else(|| {
                    Error::invalid("calibration prediction shorter than actual action index")
                })?;
                let ll = probability.ln();
                if ll.is_infinite() {
                    return Err(Error::invalid(
                        "calibration produced a zero-probability observed action",
                    ));
                }
                loglikelihood += ll;
            }
            if loglikelihood > best_loglikelihood {
                best_c = c;
                best_loglikelihood = loglikelihood;
            } else {
                break;
            }
            c += 0.05;
        }
        self.calibration_factor = best_c;
        Ok(())
    }

    fn feature_selection_by_cross_validation(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        let nfeatures = self.feature_n_count()?;
        let mut best_selection = vec![false; nfeatures];
        self.selected_features = Some(best_selection.clone());

        let all_possible_actions = self.base.all_possible_actions.clone();
        // Java constructs a fresh unseeded Random inside every crossValidation
        // call. Use a deterministic seed sequence instead.
        let mut call_seed = 0i64;
        let mut best_score = {
            let mut rng = JavaRandom::new(call_seed);
            call_seed += 1;
            cross_validation(self, x, y, instances, &all_possible_actions, 10, &mut rng)?.0
        };

        loop {
            let mut change = false;
            let mut best_last_selection = best_selection.clone();
            for index in 0..nfeatures {
                if !best_selection[index] {
                    let mut current_selection = best_selection.clone();
                    current_selection[index] = true;

                    self.selected_features = Some(current_selection.clone());
                    let score = {
                        let mut rng = JavaRandom::new(call_seed);
                        call_seed += 1;
                        cross_validation(
                            self,
                            x,
                            y,
                            instances,
                            &all_possible_actions,
                            10,
                            &mut rng,
                        )?
                        .0
                    };
                    if score > best_score {
                        best_last_selection = current_selection;
                        best_score = score;
                        change = true;
                    }
                }
            }
            best_selection = best_last_selection;
            if !change {
                break;
            }
        }

        self.selected_features = Some(best_selection);
        Ok(())
    }

    fn feature_selection_by_gain_ratio(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        fraction_of_features_to_keep: f64,
    ) -> Result<()> {
        self.selected_features = Some(select_features_by_gain_ratio(
            self.feature_n_count()?,
            x,
            y,
            fraction_of_features_to_keep,
        )?);
        Ok(())
    }

    fn predict_distribution(&self, x: &[i32], instance: &TrainingInstance) -> Result<Vec<f64>> {
        let legal = instance.possible_action_indexes(&self.base.all_possible_actions)?;
        let mut distribution = vec![0.0; self.y_size];
        let mut n_factors = 1.0; // this includes the prior

        // start with P(y)
        match &self.prior_distribution {
            Some(prior) => {
                if prior.len() != self.y_size {
                    return Err(Error::invalid(format!(
                        "prior has {} entries, expected {}",
                        prior.len(),
                        self.y_size
                    )));
                }
                for index in &legal {
                    let value = *prior.get(*index).ok_or_else(|| {
                        Error::invalid(format!("legal action index {index} out of range for prior"))
                    })?;
                    distribution[*index] = value;
                }
            }
            None => {
                for index in &legal {
                    if *index >= self.y_size {
                        return Err(Error::invalid(format!(
                            "legal action index {index} out of range for Ysize {}",
                            self.y_size
                        )));
                    }
                    distribution[*index] = 1.0;
                }
            }
        }

        // add P(x|y)
        let distributions = self.distributions.as_ref();
        for (index, value) in x.iter().enumerate() {
            if !self.check_selected_feature(index)? {
                continue;
            }
            n_factors += 1.0;
            let conditional_table = distributions
                .and_then(|tables| tables.get(index))
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "model has no distribution for feature index {index} (Java NPE/AIOOBE)"
                    ))
                })?;
            if *value < 0 {
                return Err(Error::invalid(format!(
                    "negative feature value {value} at index {index}"
                )));
            }
            let feature_value = *value as usize;
            if self.estimation_method == ESTIMATION_COUNTS {
                for label in &legal {
                    let conditional = conditional_table.distribution(*label);
                    let probability = *conditional.get(feature_value).ok_or_else(|| {
                        Error::invalid(format!(
                            "feature value {feature_value} out of range for feature {index}"
                        ))
                    })?;
                    distribution[*label] *= probability;
                }
            } else {
                for label in &legal {
                    let conditional = conditional_table.distribution_laplace(*label, LAPLACE_BETA);
                    let probability = if conditional.len() > feature_value {
                        conditional[feature_value]
                    } else {
                        1.0 / self.y_size as f64
                    };
                    distribution[*label] *= probability;
                }
            }
        }

        // add P(legal(type(y_i))|type(y))
        if self.consider_action_types {
            if let Some(selected_allowed_actiontype) = &self.selected_allowed_actiontype_prior {
                let mut legal_types = Vec::new();
                for selected in &legal {
                    let action_type =
                        *self
                            .all_possible_action_types
                            .get(*selected)
                            .ok_or_else(|| {
                                Error::invalid("legal action index out of range for action types")
                            })?;
                    if action_type >= self.y_type_size {
                        return Err(Error::invalid(format!(
                            "action type {action_type} out of range for YtypeSize {}",
                            self.y_type_size
                        )));
                    }
                    if !legal_types.contains(&action_type) {
                        legal_types.push(action_type);
                    }
                }
                n_factors += legal_types.len() as f64 - 1.0;
                let allowed_counts = self
                    .actiontypes_allowed_counts_prior
                    .as_ref()
                    .ok_or_else(|| Error::invalid("null action-type allowed counts"))?;
                for selected in &legal {
                    let selected_type = self.all_possible_action_types[*selected];
                    for allowed_type in &legal_types {
                        if *allowed_type == selected_type {
                            continue;
                        }
                        let selected_count = *selected_allowed_actiontype
                            .get(selected_type)
                            .and_then(|row| row.get(*allowed_type))
                            .ok_or_else(|| {
                                Error::invalid("action-type interaction matrix is too small")
                            })?;
                        let allowed_count =
                            *allowed_counts.get(selected_type).ok_or_else(|| {
                                Error::invalid("action-type allowed-count array is too small")
                            })?;
                        let probability = if self.estimation_method == ESTIMATION_COUNTS {
                            selected_count as f64 / allowed_count as f64
                        } else {
                            (selected_count as f64 + 1.0) / (allowed_count as f64 + 2.0)
                        };
                        distribution[*selected] *= probability;
                    }
                }
            }
        }

        // add P(legal(y_i)|y)
        if self.consider_individual_actions {
            if let Some(selected_allowed_action) = &self.selected_allowed_action_prior {
                n_factors += legal.len() as f64 - 1.0;
                let allowed_counts = self
                    .action_allowed_counts_prior
                    .as_ref()
                    .ok_or_else(|| Error::invalid("null action allowed counts"))?;
                for selected in &legal {
                    for allowed in &legal {
                        if *allowed == *selected {
                            continue;
                        }
                        let selected_count = *selected_allowed_action
                            .get(*selected)
                            .and_then(|row| row.get(*allowed))
                            .ok_or_else(|| {
                                Error::invalid("action interaction matrix is too small")
                            })?;
                        let allowed_count = *allowed_counts.get(*selected).ok_or_else(|| {
                            Error::invalid("action allowed-count array is too small")
                        })?;
                        let probability = if self.estimation_method == ESTIMATION_COUNTS {
                            selected_count as f64 / allowed_count as f64
                        } else {
                            (selected_count as f64 + 1.0) / (allowed_count as f64 + 2.0)
                        };
                        distribution[*selected] *= probability;
                    }
                }
            }
        }

        let exponent =
            1.0 / (1.0 * (1.0 - self.calibration_factor) + n_factors * self.calibration_factor);
        let mut accum = 0.0;
        for value in &mut distribution {
            *value = value.powf(exponent);
            accum += *value;
        }
        if accum <= 0.0 {
            distribution.fill(1.0 / self.y_size as f64);
        } else {
            for value in &mut distribution {
                *value /= accum;
            }
        }
        Ok(distribution)
    }

    fn save(&self, w: &mut XmlWriter) -> Result<()> {
        let x_sizes = self.x_sizes.as_ref().ok_or_else(|| {
            Error::invalid("cannot save ActionInterdependenceModel with null Xsizes (Java NPE)")
        })?;
        let prior = self.prior_distribution.as_ref().ok_or_else(|| {
            Error::invalid(
                "cannot save an untrained ActionInterdependenceModel: priorDistribution is null (Java NPE)",
            )
        })?;
        let action_allowed_counts = self.action_allowed_counts_prior.as_ref().ok_or_else(|| {
            Error::invalid("cannot save: action_allowed_counts_prior is null (Java NPE)")
        })?;
        let selected_allowed_action =
            self.selected_allowed_action_prior.as_ref().ok_or_else(|| {
                Error::invalid("cannot save: selected_allowed_action_prior is null (Java NPE)")
            })?;
        let actiontypes_allowed_counts = self
            .actiontypes_allowed_counts_prior
            .as_ref()
            .ok_or_else(|| {
                Error::invalid("cannot save: actiontypes_allowed_counts_prior is null (Java NPE)")
            })?;
        let selected_allowed_actiontype = self
            .selected_allowed_actiontype_prior
            .as_ref()
            .ok_or_else(|| {
                Error::invalid("cannot save: selected_allowed_actiontype_prior is null (Java NPE)")
            })?;
        let distributions = self
            .distributions
            .as_ref()
            .ok_or_else(|| Error::invalid("cannot save: distributions is null (Java NPE)"))?;

        w.open_attrs(
            "ActionInterdependenceModel",
            &format!(
                "estimationMethod=\"{}\" Ysize=\"{}\" calibrationFactor=\"{}\" nfeatures=\"{}\" featureGenerationClass=\"{}\"",
                self.estimation_method,
                self.y_size,
                model_xml::java_double_to_string(self.calibration_factor),
                distributions.len(),
                self.base.feature_generator.name()
            ),
        );
        w.open("Xsizes");
        for value in x_sizes {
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
        if let Some(selected_features) = &self.selected_features {
            w.open("selectedFeatures");
            for value in selected_features {
                w.raw(&format!("{value} "));
            }
            w.raw("\n");
            w.close("selectedFeatures");
        }
        w.open("action_allowed_counts_prior");
        for value in action_allowed_counts {
            w.raw(&format!("{value} "));
        }
        w.raw("\n");
        w.close("action_allowed_counts_prior");
        w.open("selected_action_pairs_prior");
        for row in selected_allowed_action {
            for value in row {
                w.raw(&format!("{value} "));
            }
            w.raw("\n");
        }
        w.close("selected_action_pairs_prior");
        w.open("actiontypes_allowed_counts_prior");
        for value in actiontypes_allowed_counts {
            w.raw(&format!("{value} "));
        }
        w.raw("\n");
        w.close("actiontypes_allowed_counts_prior");
        w.open("selected_allowed_actiontype_prior");
        for row in selected_allowed_actiontype {
            for value in row {
                w.raw(&format!("{value} "));
            }
            w.raw("\n");
        }
        w.close("selected_allowed_actiontype_prior");
        for distribution in distributions {
            distribution.save(w);
        }
        w.close("ActionInterdependenceModel");
        Ok(())
    }

    fn load(&mut self, element: Node<'_, '_>) -> Result<()> {
        if element.tag_name().name() != "ActionInterdependenceModel" {
            return Err(Error::Xml(format!(
                "head tag '{}' is not 'ActionInterdependenceModel'",
                element.tag_name().name()
            )));
        }
        self.all_possible_action_types = self
            .base
            .all_possible_actions
            .iter()
            .map(|action| action.get_type() as usize)
            .collect();
        self.y_type_size = NUMBER_OF_ACTION_TYPES as usize;
        let feature_generation_class = xml::req_attr(element, "featureGenerationClass")?;
        self.base.feature_generator =
            model_xml::feature_generator_from_class(feature_generation_class)?;
        self.estimation_method = xml::attr_i32(element, "estimationMethod")?;
        let y_size = xml::attr_i32(element, "Ysize")?;
        if y_size < 0 {
            return Err(Error::Xml(
                "ActionInterdependenceModel: negative Ysize".to_string(),
            ));
        }
        self.y_size = y_size as usize;
        self.calibration_factor = xml::req_attr(element, "calibrationFactor")?
            .parse::<f64>()
            .map_err(|_| Error::Xml("invalid calibrationFactor".to_string()))?;
        let nfeatures = xml::attr_i32(element, "nfeatures")?;
        if nfeatures < 0 {
            return Err(Error::Xml(
                "ActionInterdependenceModel: negative nfeatures".to_string(),
            ));
        }
        let nfeatures = nfeatures as usize;

        let xsizes_xml = xml::req_child(element, "Xsizes")?;
        let xsizes = model_xml::parse_i32_list(xsizes_xml, nfeatures, "Xsizes")?;
        let mut x_sizes = Vec::with_capacity(nfeatures);
        for value in xsizes {
            if value < 0 {
                return Err(Error::Xml("Xsizes contains a negative value".to_string()));
            }
            x_sizes.push(value as usize);
        }
        self.x_sizes = Some(x_sizes);

        let prior_xml = xml::req_child(element, "priorDistribution")?;
        self.prior_distribution = Some(model_xml::parse_f64_list(
            prior_xml,
            self.y_size,
            "priorDistribution",
        )?);

        self.selected_features = match xml::child(element, "selectedFeatures") {
            Some(selected_xml) => Some(model_xml::parse_bool_list(
                selected_xml,
                nfeatures,
                "selectedFeatures",
            )?),
            None => None,
        };

        let allowed_counts_xml = xml::req_child(element, "action_allowed_counts_prior")?;
        self.action_allowed_counts_prior = Some(model_xml::parse_i32_list(
            allowed_counts_xml,
            self.y_size,
            "action_allowed_counts_prior",
        )?);

        let selected_pairs_xml = xml::req_child(element, "selected_action_pairs_prior")?;
        self.selected_allowed_action_prior = Some(model_xml::parse_i32_matrix(
            selected_pairs_xml,
            self.y_size,
            self.y_size,
            "selected_action_pairs_prior",
        )?);

        let type_counts_xml = xml::req_child(element, "actiontypes_allowed_counts_prior")?;
        self.actiontypes_allowed_counts_prior = Some(model_xml::parse_i32_list(
            type_counts_xml,
            self.y_type_size,
            "actiontypes_allowed_counts_prior",
        )?);

        let type_pairs_xml = xml::req_child(element, "selected_allowed_actiontype_prior")?;
        self.selected_allowed_actiontype_prior = Some(model_xml::parse_i32_matrix(
            type_pairs_xml,
            self.y_type_size,
            self.y_type_size,
            "selected_allowed_actiontype_prior",
        )?);

        let cpd_xml_l = model_xml::element_children_named(element, "DiscreteCPD");
        let mut distributions = Vec::with_capacity(nfeatures);
        for cpd_xml in cpd_xml_l.iter().take(nfeatures) {
            distributions.push(DiscreteCPD::from_xml(*cpd_xml)?);
        }
        if distributions.len() < nfeatures {
            return Err(Error::Xml(format!(
                "ActionInterdependenceModel: {} DiscreteCPD children, expected {nfeatures}",
                distributions.len()
            )));
        }
        self.distributions = Some(distributions);
        Ok(())
    }
}
