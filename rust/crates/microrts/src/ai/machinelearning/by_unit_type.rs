//! `BayesianModelByUnitTypeWithDefaultModel`
//! (`ai.machinelearning.bayes.BayesianModelByUnitTypeWithDefaultModel`).

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::units::UnitTypeTable;
use crate::xml::{self, XmlWriter};
use roxmltree::Node;

use super::bayesian_model::{BayesianModel, BayesianModelBase};
use super::featuregeneration::TrainingInstance;
use super::model_xml;

pub struct BayesianModelByUnitTypeWithDefaultModel {
    pub base: BayesianModelBase,
    pub template_model: Box<dyn BayesianModel>,
    /// Java keys its `HashMap<UnitType, BayesianModel>` by `UnitType`, whose
    /// equality/hash are the type name. A `BTreeMap<String, _>` reproduces the
    /// lookup semantics and gives deterministic XML ordering (Java's HashMap
    /// order is unspecified).
    pub unit_models: BTreeMap<String, Box<dyn BayesianModel>>,
    pub default_model: Option<Box<dyn BayesianModel>>,
}

impl BayesianModelByUnitTypeWithDefaultModel {
    pub fn new(
        utt: UnitTypeTable,
        template_model: Box<dyn BayesianModel>,
        name: impl Into<String>,
    ) -> Self {
        let feature_generator = template_model.feature_generator();
        let base = BayesianModelBase::new(utt, feature_generator, name);
        Self {
            base,
            template_model,
            unit_models: BTreeMap::new(),
            default_model: None,
        }
    }

    pub fn from_xml(
        element: Node<'_, '_>,
        utt: UnitTypeTable,
        template_model: Box<dyn BayesianModel>,
        name: impl Into<String>,
    ) -> Result<Self> {
        let mut model = Self::new(utt, template_model, name);
        model.load(element)?;
        Ok(model)
    }

    fn partition(
        &self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<BTreeMap<String, Vec<usize>>> {
        if y.len() < x.len() || instances.len() < x.len() {
            return Err(Error::invalid(
                "BayesianModelByUnitTypeWithDefaultModel: data sizes do not match",
            ));
        }
        let mut partitions: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, instance) in instances.iter().enumerate().take(x.len()) {
            let unit = instance.unit().ok_or_else(|| {
                Error::invalid("BayesianModelByUnitTypeWithDefaultModel: instance has no unit")
            })?;
            let unit_type = instance
                .gs
                .utt()
                .unit_types
                .get(unit.type_id)
                .ok_or_else(|| Error::invalid("unit type out of range"))?;
            partitions
                .entry(unit_type.name.clone())
                .or_default()
                .push(index);
        }
        Ok(partitions)
    }

    fn ensure_unit_model(&mut self, name: &str) -> &mut Box<dyn BayesianModel> {
        if !self.unit_models.contains_key(name) {
            self.unit_models
                .insert(name.to_string(), self.template_model.clone_box());
        }
        self.unit_models.get_mut(name).unwrap()
    }

    fn ensure_default_model(&mut self) -> &mut Box<dyn BayesianModel> {
        if self.default_model.is_none() {
            self.default_model = Some(self.template_model.clone_box());
        }
        self.default_model.as_mut().unwrap()
    }
}

impl BayesianModel for BayesianModelByUnitTypeWithDefaultModel {
    fn base(&self) -> &BayesianModelBase {
        &self.base
    }

    fn clone_box(&self) -> Box<dyn BayesianModel> {
        // Java's clone returns a fresh wrapper with the same template and no
        // per-unit or default models.
        Box::new(Self::new(
            self.base.utt.clone(),
            self.template_model.clone_box(),
            self.base.name.clone(),
        ))
    }

    fn clear_training(&mut self) -> Result<()> {
        for model in self.unit_models.values_mut() {
            model.clear_training()?;
        }
        match &mut self.default_model {
            Some(model) => model.clear_training(),
            None => Err(Error::invalid(
                "defaultModel is null (Java NullPointerException)",
            )),
        }
    }

    fn train(&mut self, x: &[Vec<i32>], y: &[usize], instances: &[TrainingInstance]) -> Result<()> {
        let partitions = self.partition(x, y, instances)?;
        for (unit_type, indexes) in &partitions {
            let x_ut: Vec<Vec<i32>> = indexes.iter().map(|index| x[*index].clone()).collect();
            let y_ut: Vec<usize> = indexes.iter().map(|index| y[*index]).collect();
            let i_ut: Vec<TrainingInstance> = indexes
                .iter()
                .map(|index| instances[*index].clone())
                .collect();
            self.ensure_unit_model(unit_type)
                .train(&x_ut, &y_ut, &i_ut)?;
        }
        self.ensure_default_model().train(x, y, instances)?;
        Ok(())
    }

    fn calibrate_probabilities(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        let partitions = self.partition(x, y, instances)?;
        for (unit_type, indexes) in &partitions {
            let x_ut: Vec<Vec<i32>> = indexes.iter().map(|index| x[*index].clone()).collect();
            let y_ut: Vec<usize> = indexes.iter().map(|index| y[*index]).collect();
            let i_ut: Vec<TrainingInstance> = indexes
                .iter()
                .map(|index| instances[*index].clone())
                .collect();
            self.ensure_unit_model(unit_type)
                .calibrate_probabilities(&x_ut, &y_ut, &i_ut)?;
        }
        self.ensure_default_model()
            .calibrate_probabilities(x, y, instances)?;
        Ok(())
    }

    fn feature_selection_by_gain_ratio(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        fraction_of_features_to_keep: f64,
    ) -> Result<()> {
        // Java passes the full data set to every per-type model (it does not
        // partition here), before doing the same for the default model.
        for model in self.unit_models.values_mut() {
            model.feature_selection_by_gain_ratio(x, y, fraction_of_features_to_keep)?;
        }
        self.ensure_default_model()
            .feature_selection_by_gain_ratio(x, y, fraction_of_features_to_keep)?;
        Ok(())
    }

    fn feature_selection_by_cross_validation(
        &mut self,
        x: &[Vec<i32>],
        y: &[usize],
        instances: &[TrainingInstance],
    ) -> Result<()> {
        let partitions = self.partition(x, y, instances)?;
        for (unit_type, indexes) in &partitions {
            let x_ut: Vec<Vec<i32>> = indexes.iter().map(|index| x[*index].clone()).collect();
            let y_ut: Vec<usize> = indexes.iter().map(|index| y[*index]).collect();
            let i_ut: Vec<TrainingInstance> = indexes
                .iter()
                .map(|index| instances[*index].clone())
                .collect();
            self.ensure_unit_model(unit_type)
                .feature_selection_by_cross_validation(&x_ut, &y_ut, &i_ut)?;
        }
        self.ensure_default_model()
            .feature_selection_by_cross_validation(x, y, instances)?;
        Ok(())
    }

    fn predict_distribution(&self, x: &[i32], instance: &TrainingInstance) -> Result<Vec<f64>> {
        let unit = instance.unit().ok_or_else(|| {
            Error::invalid("BayesianModelByUnitTypeWithDefaultModel: instance has no unit")
        })?;
        let unit_type = instance
            .gs
            .utt()
            .unit_types
            .get(unit.type_id)
            .ok_or_else(|| Error::invalid("unit type out of range"))?;
        if let Some(model) = self.unit_models.get(&unit_type.name) {
            model.predict_distribution(x, instance)
        } else {
            self.default_model
                .as_ref()
                .ok_or_else(|| Error::invalid("defaultModel is null (Java NullPointerException)"))?
                .predict_distribution(x, instance)
        }
    }

    fn save(&self, w: &mut XmlWriter) -> Result<()> {
        w.open("BayesianModelByUnitTypeWithDefaultModel");
        for (name, model) in &self.unit_models {
            let type_id =
                self.base.utt.index_of_name(name).ok_or_else(|| {
                    Error::invalid(format!("cannot save unknown unit type '{name}'"))
                })?;
            let type_row = &self.base.utt.unit_types[type_id];
            w.open_attrs(
                "UnitType",
                &format!("name=\"{}\" ID=\"{}\"", type_row.name, type_row.id),
            );
            model.save(w)?;
            w.close("UnitType");
        }
        let default_model = self
            .default_model
            .as_ref()
            .ok_or_else(|| Error::invalid("cannot save: defaultModel is null (Java NPE)"))?;
        w.open("defaultModel");
        default_model.save(w)?;
        w.close("defaultModel");
        w.close("BayesianModelByUnitTypeWithDefaultModel");
        Ok(())
    }

    fn load(&mut self, element: Node<'_, '_>) -> Result<()> {
        if element.tag_name().name() != "BayesianModelByUnitTypeWithDefaultModel" {
            return Err(Error::Xml(format!(
                "head tag '{}' is not 'BayesianModelByUnitTypeWithDefaultModel'",
                element.tag_name().name()
            )));
        }
        for unit_type_xml in model_xml::element_children_named(element, "UnitType") {
            let name = xml::req_attr(unit_type_xml, "name")?.to_string();
            if self.base.utt.index_of_name(&name).is_none() {
                return Err(Error::Xml(format!(
                    "unknown unit type '{name}' in BayesianModelByUnitTypeWithDefaultModel"
                )));
            }
            let child = model_xml::first_element_child(unit_type_xml)?;
            let mut model = self.template_model.clone_box();
            model.load(child)?;
            self.unit_models.insert(name, model);
        }
        let default_xml = xml::req_child(element, "defaultModel")?;
        let child = model_xml::first_element_child(default_xml)?;
        let mut model = self.template_model.clone_box();
        model.load(child)?;
        self.default_model = Some(model);
        Ok(())
    }
}
