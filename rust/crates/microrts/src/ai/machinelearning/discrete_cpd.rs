//! `DiscreteCPD`: a table of `P(Y | X)` counts.
//!
//! Java's constructor calls its dimensions `Xvalues` (first) and `Yvalues`
//! (second), but the Bayesian code constructs `new DiscreteCPD(Ysize, Xsize)`
//! and calls `addObservation(label, value)`. Consequently the first dimension
//! is really the class/label axis and the second is the feature-value axis.
//! `distribution(x)` therefore numerically returns `P(feature = x | label)`,
//! despite the parameter name. This layout is preserved so the Java XML files
//! load unchanged.

use crate::error::{Error, Result};
use crate::xml::{self, XmlWriter};
use roxmltree::Node;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscreteCPD {
    pub x_values: usize,
    pub y_values: usize,
    pub counts: Vec<Vec<u32>>,
}

impl DiscreteCPD {
    /// Equivalent to `new DiscreteCPD(nX, nY)`.
    pub fn new(x_values: usize, y_values: usize) -> Self {
        Self {
            x_values,
            y_values,
            counts: vec![vec![0; y_values]; x_values],
        }
    }

    /// Corrected, self-documenting constructor for the orientation the Bayes
    /// models actually use: `counts[label][feature_value]`.
    ///
    /// Java calls the first dimension `Xvalues` and the second `Yvalues`, but
    /// every model constructs `new DiscreteCPD(Ysize, Xsize)` and indexes the
    /// table by `(label, feature_value)`. This constructor makes that ordering
    /// explicit without changing the Java-compatible XML layout.
    pub fn new_label_feature(label_values: usize, feature_values: usize) -> Self {
        Self::new(label_values, feature_values)
    }

    /// Number of class/label rows (Java's first, misnamed `Xvalues` axis).
    pub fn label_count(&self) -> usize {
        self.x_values
    }

    /// Number of feature values per label (Java's second, misnamed `Yvalues`
    /// axis).
    pub fn feature_value_count(&self) -> usize {
        self.y_values
    }

    /// Corrected equivalent of `addObservation(label, feature_value)`.
    ///
    /// Unlike [`DiscreteCPD::add_observation`], invalid indexes are reported
    /// with a `Result` instead of panicking.
    pub fn try_add_labeled_observation(
        &mut self,
        label: usize,
        feature_value: usize,
    ) -> Result<()> {
        let row = self.counts.get_mut(label).ok_or_else(|| {
            Error::invalid(format!(
                "DiscreteCPD: label {label} out of bounds for {} labels",
                self.x_values
            ))
        })?;
        let count = row.get_mut(feature_value).ok_or_else(|| {
            Error::invalid(format!(
                "DiscreteCPD: feature value {feature_value} out of bounds for {} values",
                self.y_values
            ))
        })?;
        *count += 1;
        Ok(())
    }

    /// Corrected equivalent of `distribution(label)`: `P(feature | label)`.
    pub fn label_distribution(&self, label: usize) -> Vec<f64> {
        self.distribution(label)
    }

    /// Corrected equivalent of `distributionLaplace(label, beta)`.
    pub fn label_distribution_laplace(&self, label: usize, beta: f64) -> Vec<f64> {
        self.distribution_laplace(label, beta)
    }

    /// Verify that a CPD loaded from a model file has the orientation the
    /// model indexes with. A file whose `Xvalues`/`Yvalues` attributes are
    /// swapped loads silently in Java and then returns the wrong row (or a
    /// uniform fallback), so corrected models validate this eagerly.
    pub fn validate_orientation(&self, labels: usize, feature_values: usize) -> Result<()> {
        if self.x_values != labels || self.y_values != feature_values {
            return Err(Error::Xml(format!(
                "DiscreteCPD dimensions are (Xvalues={}, Yvalues={}), expected (Xvalues={labels} [label axis], Yvalues={feature_values} [feature-value axis]); the dimensions appear swapped",
                self.x_values, self.y_values
            )));
        }
        Ok(())
    }

    /// Equivalent to `addObservation(X, Y)`.
    ///
    /// Java throws `ArrayIndexOutOfBoundsException` on an invalid index; this
    /// method panics for the same reason. Fallible callers (`train`) validate
    /// first and report an `Error`.
    pub fn add_observation(&mut self, x: usize, y: usize) {
        assert!(
            x < self.x_values && y < self.y_values,
            "DiscreteCPD.addObservation: index ({x}, {y}) out of bounds ({}x{})",
            self.x_values,
            self.y_values
        );
        self.counts[x][y] += 1;
    }

    pub fn marginalized_counts(&self) -> Vec<u32> {
        let mut marginalized = vec![0; self.y_values];
        for row in &self.counts {
            for (value, count) in row.iter().enumerate() {
                marginalized[value] += *count;
            }
        }
        marginalized
    }

    pub fn marginalized_distribution(&self) -> Vec<f64> {
        let counts = self.marginalized_counts();
        let accum: u32 = counts.iter().sum();
        counts
            .iter()
            .map(|count| *count as f64 / accum as f64)
            .collect()
    }

    pub fn marginalized_distribution_laplace(&self, beta: f64) -> Vec<f64> {
        let counts = self.marginalized_counts();
        let accum: u32 = counts.iter().sum();
        let denominator = accum as f64 + beta * self.y_values as f64;
        counts
            .iter()
            .map(|count| (*count as f64 + beta) / denominator)
            .collect()
    }

    /// Equivalent to `distribution(Xvalue)`.
    pub fn distribution(&self, x_value: usize) -> Vec<f64> {
        if x_value >= self.x_values {
            return vec![1.0 / self.y_values.max(1) as f64; self.y_values];
        }
        let accum: u32 = self.counts[x_value].iter().sum();
        self.counts[x_value]
            .iter()
            .map(|count| *count as f64 / accum as f64)
            .collect()
    }

    /// Equivalent to `distributionLaplace(Xvalue, beta)`.
    pub fn distribution_laplace(&self, x_value: usize, beta: f64) -> Vec<f64> {
        if x_value >= self.x_values {
            return vec![1.0 / self.y_values.max(1) as f64; self.y_values];
        }
        let accum: u32 = self.counts[x_value].iter().sum();
        let denominator = accum as f64 + beta * self.y_values as f64;
        self.counts[x_value]
            .iter()
            .map(|count| (*count as f64 + beta) / denominator)
            .collect()
    }

    pub fn save(&self, w: &mut XmlWriter) {
        w.open_attrs(
            "DiscreteCPD",
            &format!(
                "Xvalues=\"{}\" Yvalues=\"{}\"",
                self.x_values, self.y_values
            ),
        );
        for row in &self.counts {
            for count in row {
                w.raw(&format!("{count} "));
            }
            w.raw("\n");
        }
        w.close("DiscreteCPD");
    }

    pub fn from_xml(node: Node<'_, '_>) -> Result<Self> {
        if node.tag_name().name() != "DiscreteCPD" {
            return Err(Error::Xml(format!(
                "head tag '{}' is not 'DiscreteCPD'",
                node.tag_name().name()
            )));
        }
        let x_values = xml::attr_i32(node, "Xvalues")?;
        let y_values = xml::attr_i32(node, "Yvalues")?;
        if x_values < 0 || y_values < 0 {
            return Err(Error::Xml("DiscreteCPD: negative dimension".to_string()));
        }
        let x_values = x_values as usize;
        let y_values = y_values as usize;
        let expected = x_values
            .checked_mul(y_values)
            .ok_or_else(|| Error::Xml("DiscreteCPD: dimension overflow".to_string()))?;
        let text = xml::text(node);
        let mut flat = Vec::with_capacity(expected);
        for token in text.split_whitespace() {
            flat.push(
                token
                    .parse::<u32>()
                    .map_err(|_| Error::Xml(format!("DiscreteCPD: invalid count '{token}'")))?,
            );
            if flat.len() == expected {
                break;
            }
        }
        if flat.len() < expected {
            return Err(Error::Xml(format!(
                "DiscreteCPD: {} counts, expected {expected}",
                flat.len()
            )));
        }
        let mut counts = Vec::with_capacity(x_values);
        for row in 0..x_values {
            counts.push(flat[row * y_values..(row + 1) * y_values].to_vec());
        }
        Ok(Self {
            x_values,
            y_values,
            counts,
        })
    }
}
