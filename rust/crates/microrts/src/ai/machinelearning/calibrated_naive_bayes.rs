//! `CalibratedNaiveBayes` (`ai.machinelearning.bayes.CalibratedNaiveBayes`).
//!
//! The Java source comment calls this a "WRONG NaiveBayes equation"; the
//! probability normalisation is kept exactly as written.

use std::rc::Rc;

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

pub struct CalibratedNaiveBayes {
    pub base: BayesianModelBase,
    pub x_sizes: Vec<usize>,
    pub y_size: usize,
    pub estimation_method: i32,
    pub calibration_factor: f64,
    pub prior_distribution: Option<Vec<f64>>,
    pub distributions: Vec<DiscreteCPD>,
    pub selected_features: Option<Vec<bool>>,
}

impl CalibratedNaiveBayes {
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
        let base = BayesianModelBase::new(utt, feature_generator, name);
        let distributions = x_sizes
            .iter()
            .map(|size| DiscreteCPD::new(y_size, *size))
            .collect();
        Self {
            base,
            x_sizes,
            y_size,
            estimation_method: estimation,
            calibration_factor: correction_factor,
            prior_distribution: None,
            distributions,
            selected_features: None,
        }
    }

    pub fn from_xml(
        element: Node<'_, '_>,
        utt: UnitTypeTable,
        name: impl Into<String>,
    ) -> Result<Self> {
        let mut model = Self {
            base: BayesianModelBase::new(utt, Rc::new(FeatureGeneratorEmpty), name),
            x_sizes: Vec::new(),
            y_size: 0,
            estimation_method: ESTIMATION_COUNTS,
            calibration_factor: 0.0,
            prior_distribution: None,
            distributions: Vec::new(),
            selected_features: None,
        };
        model.load(element)?;
        Ok(model)
    }

    /// Equivalent to `predictDistribution(x, ti, correction)`. The training
    /// instance is unused by this model, as in Java.
    pub fn predict_distribution_with_correction(
        &self,
        x: &[i32],
        correction: f64,
    ) -> Result<Vec<f64>> {
        let mut distribution = match &self.prior_distribution {
            Some(prior) => {
                if prior.len() != self.y_size {
                    return Err(Error::invalid(format!(
                        "prior has {} entries, expected {}",
                        prior.len(),
                        self.y_size
                    )));
                }
                prior.clone()
            }
            None => vec![1.0; self.y_size],
        };

        let mut n_used_features = 1.0; // this includes the prior
        for (index, value) in x.iter().enumerate() {
            if let Some(selected) = &self.selected_features {
                let used = *selected.get(index).ok_or_else(|| {
                    Error::invalid(format!(
                        "selectedFeatures has {} entries, feature index is {index}",
                        selected.len()
                    ))
                })?;
                if !used {
                    continue;
                }
            }
            n_used_features += 1.0;
            let distribution_index = self.distributions.get(index).ok_or_else(|| {
                Error::invalid(format!(
                    "model has {} feature distributions, feature index is {index}",
                    self.distributions.len()
                ))
            })?;
            if *value < 0 {
                return Err(Error::invalid(format!(
                    "negative feature value {value} at index {index}"
                )));
            }
            let feature_value = *value as usize;
            if self.estimation_method == ESTIMATION_COUNTS {
                for (label, slot) in distribution.iter_mut().enumerate() {
                    let conditional = distribution_index.distribution(label);
                    let probability = *conditional.get(feature_value).ok_or_else(|| {
                        Error::invalid(format!(
                            "feature value {feature_value} out of range for feature {index}"
                        ))
                    })?;
                    *slot *= probability;
                }
            } else {
                for (label, slot) in distribution.iter_mut().enumerate() {
                    let conditional = distribution_index.distribution_laplace(label, LAPLACE_BETA);
                    let probability = if conditional.len() > feature_value {
                        conditional[feature_value]
                    } else {
                        1.0 / self.y_size as f64
                    };
                    *slot *= probability;
                }
            }
        }

        let exponent = 1.0 / (1.0 * (1.0 - correction) + n_used_features * correction);
        let mut accum = 0.0;
        for value in &mut distribution {
            *value = value.powf(exponent);
            accum += *value;
        }
        if accum <= 0.0 {
            // if 0 accum, then just make uniform distribution:
            distribution.fill(1.0 / self.y_size as f64);
        } else {
            for value in &mut distribution {
                *value /= accum;
            }
        }
        Ok(distribution)
    }
}

impl BayesianModel for CalibratedNaiveBayes {
    fn base(&self) -> &BayesianModelBase {
        &self.base
    }

    fn clone_box(&self) -> Box<dyn BayesianModel> {
        // Java's clone constructor creates a fresh, untrained model.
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
        self.distributions = self
            .x_sizes
            .iter()
            .map(|size| DiscreteCPD::new(self.y_size, *size))
            .collect();
        // Java leaves prior_distribution untouched here.
        Ok(())
    }

    fn train(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        _instances: &[TrainingInstance],
    ) -> Result<()> {
        if y.len() < x.len() {
            return Err(Error::invalid(format!(
                "train: {} feature rows but {} labels",
                x.len(),
                y.len()
            )));
        }
        let nfeatures = self.distributions.len();
        let mut prior = vec![0.0; self.y_size];
        for (index, row) in x.iter().enumerate() {
            if row.len() < nfeatures {
                return Err(Error::invalid(format!(
                    "train: row {index} has {} features, expected at least {nfeatures}",
                    row.len()
                )));
            }
            let label = y[index];
            if label >= self.y_size {
                return Err(Error::invalid(format!(
                    "train: label {label} out of range for Ysize {}",
                    self.y_size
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
                if value >= self.distributions[feature].y_values {
                    return Err(Error::invalid(format!(
                        "train: feature {feature} value {value} out of range for Xsize {}",
                        self.distributions[feature].y_values
                    )));
                }
                if label >= self.distributions[feature].x_values {
                    return Err(Error::invalid(format!(
                        "train: label {label} out of range for CPD Ysize {}",
                        self.distributions[feature].x_values
                    )));
                }
                self.distributions[feature].add_observation(label, value);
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
                    // Java prints diagnostics and calls System.exit(1).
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
                // once this starts going down, it will always go down...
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
        let nfeatures = self.distributions.len();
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
            self.distributions.len(),
            x,
            y,
            fraction_of_features_to_keep,
        )?);
        Ok(())
    }

    fn predict_distribution(&self, x: &[i32], _instance: &TrainingInstance) -> Result<Vec<f64>> {
        self.predict_distribution_with_correction(x, self.calibration_factor)
    }

    fn save(&self, w: &mut XmlWriter) -> Result<()> {
        let Some(prior) = &self.prior_distribution else {
            return Err(Error::invalid(
                "cannot save an untrained CalibratedNaiveBayes: priorDistribution is null (Java NPE)",
            ));
        };
        if self.x_sizes.len() != self.distributions.len() {
            return Err(Error::invalid(
                "cannot save: Xsizes and distributions have different lengths",
            ));
        }
        w.open_attrs(
            "CalibratedNaiveBayes",
            &format!(
                "estimationMethod=\"{}\" Ysize=\"{}\" calibrationFactor=\"{}\" nfeatures=\"{}\" featureGenerationClass=\"{}\"",
                self.estimation_method,
                self.y_size,
                model_xml::java_double_to_string(self.calibration_factor),
                self.distributions.len(),
                self.base.feature_generator.name()
            ),
        );
        w.open("Xsizes");
        for value in &self.x_sizes {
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
        for distribution in &self.distributions {
            distribution.save(w);
        }
        // Java bug: the opening tag is CalibratedNaiveBayes, but the closing
        // tag is SimpleNaiveBayes. Preserved so saved files match Java byte for
        // byte (and intentionally fail to parse).
        w.close("SimpleNaiveBayes");
        Ok(())
    }

    fn load(&mut self, element: Node<'_, '_>) -> Result<()> {
        if element.tag_name().name() != "CalibratedNaiveBayes" {
            return Err(Error::Xml(format!(
                "head tag '{}' is not 'CalibratedNaiveBayes' (Java reports 'SimpleNaiveBayes')",
                element.tag_name().name()
            )));
        }
        let feature_generation_class = xml::req_attr(element, "featureGenerationClass")?;
        self.base.feature_generator =
            model_xml::feature_generator_from_class(feature_generation_class)?;
        self.estimation_method = xml::attr_i32(element, "estimationMethod")?;
        let y_size = xml::attr_i32(element, "Ysize")?;
        if y_size < 0 {
            return Err(Error::Xml(
                "CalibratedNaiveBayes: negative Ysize".to_string(),
            ));
        }
        self.y_size = y_size as usize;
        self.calibration_factor = xml::req_attr(element, "calibrationFactor")?
            .parse::<f64>()
            .map_err(|_| Error::Xml("invalid calibrationFactor".to_string()))?;
        let nfeatures = xml::attr_i32(element, "nfeatures")?;
        if nfeatures < 0 {
            return Err(Error::Xml(
                "CalibratedNaiveBayes: negative nfeatures".to_string(),
            ));
        }
        let nfeatures = nfeatures as usize;

        let xsizes_xml = xml::req_child(element, "Xsizes")?;
        let xsizes = model_xml::parse_i32_list(xsizes_xml, nfeatures, "Xsizes")?;
        self.x_sizes = Vec::with_capacity(nfeatures);
        for value in xsizes {
            if value < 0 {
                return Err(Error::Xml("Xsizes contains a negative value".to_string()));
            }
            self.x_sizes.push(value as usize);
        }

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

        let cpd_xml_l = model_xml::element_children_named(element, "DiscreteCPD");
        self.distributions = Vec::with_capacity(nfeatures);
        for cpd_xml in cpd_xml_l.iter().take(nfeatures) {
            self.distributions.push(DiscreteCPD::from_xml(*cpd_xml)?);
        }
        if self.distributions.len() < nfeatures {
            return Err(Error::Xml(format!(
                "CalibratedNaiveBayes: {} DiscreteCPD children, expected {nfeatures}",
                self.distributions.len()
            )));
        }
        Ok(())
    }
}
