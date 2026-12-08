//! Shared parsing helpers for the Bayes model XML formats.
//!
//! The Java models call `Element.getTextTrim()` and then `split(" ")` (or
//! `split(" |\n")` for matrices). Splitting on any whitespace accepts the same
//! files and is insensitive to CRLF checkouts.

use std::rc::Rc;

use crate::error::{Error, Result};
use crate::xml;
use roxmltree::Node;

use super::featuregeneration::{
    FeatureGenerator, FeatureGeneratorComplex, FeatureGeneratorEmpty, FeatureGeneratorSimple,
};

pub(crate) fn parse_i32_list(node: Node<'_, '_>, expected: usize, what: &str) -> Result<Vec<i32>> {
    let text = xml::text(node);
    let mut values = Vec::with_capacity(expected);
    for token in text.split_whitespace() {
        values.push(
            token.parse::<i32>().map_err(|_| {
                Error::Xml(format!("<{what}> contains a non-integer value '{token}'"))
            })?,
        );
        if values.len() == expected {
            break;
        }
    }
    if values.len() < expected {
        return Err(Error::Xml(format!(
            "<{what}> has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

pub(crate) fn parse_bool_list(
    node: Node<'_, '_>,
    expected: usize,
    what: &str,
) -> Result<Vec<bool>> {
    let text = xml::text(node);
    let mut values = Vec::with_capacity(expected);
    for token in text.split_whitespace() {
        // Java Boolean.parseBoolean: only "true" (ignoring case) is true.
        values.push(token.eq_ignore_ascii_case("true"));
        if values.len() == expected {
            break;
        }
    }
    if values.len() < expected {
        return Err(Error::Xml(format!(
            "<{what}> has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

/// Format an `f64` the way Java's `Double.toString` does for the values found
/// in model files: plain decimal for `1e-3 <= |v| < 1e7`, scientific notation
/// outside that range, an explicit `.0`, and the `NaN`/`Infinity` spellings.
pub(crate) fn java_double_to_string(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value == f64::INFINITY {
        return "Infinity".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "-Infinity".to_string();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let magnitude = value.abs();
    if magnitude < 1e-3 || magnitude >= 1e7 {
        let scientific = format!("{value:e}");
        let (mantissa, exponent) = scientific
            .split_once('e')
            .expect("Rust formats finite floats with an exponent");
        let mantissa = if mantissa.contains('.') {
            mantissa.to_string()
        } else {
            format!("{mantissa}.0")
        };
        format!("{mantissa}E{exponent}")
    } else {
        let plain = format!("{value}");
        if plain.contains('.') {
            plain
        } else {
            format!("{plain}.0")
        }
    }
}

pub(crate) fn parse_f64_list(node: Node<'_, '_>, expected: usize, what: &str) -> Result<Vec<f64>> {
    let text = xml::text(node);
    let mut values = Vec::with_capacity(expected);
    for token in text.split_whitespace() {
        values.push(
            token.parse::<f64>().map_err(|_| {
                Error::Xml(format!("<{what}> contains a non-numeric value '{token}'"))
            })?,
        );
        if values.len() == expected {
            break;
        }
    }
    if values.len() < expected {
        return Err(Error::Xml(format!(
            "<{what}> has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

/// Resolve Java's `featureGenerationClass` attribute.
///
/// Java leaves the generator null for an unknown name and crashes on first use;
/// Rust reports the unknown class immediately.
pub(crate) fn feature_generator_from_class(name: &str) -> Result<Rc<dyn FeatureGenerator>> {
    if name.contains("FeatureGeneratorEmpty") {
        Ok(Rc::new(FeatureGeneratorEmpty))
    } else if name.contains("FeatureGeneratorSimple") {
        Ok(Rc::new(FeatureGeneratorSimple))
    } else if name.contains("FeatureGeneratorComplex") {
        Ok(Rc::new(FeatureGeneratorComplex))
    } else {
        Err(Error::Xml(format!(
            "unknown featureGenerationClass '{name}'"
        )))
    }
}

pub(crate) fn parse_i32_matrix(
    node: Node<'_, '_>,
    rows: usize,
    columns: usize,
    what: &str,
) -> Result<Vec<Vec<i32>>> {
    let expected = rows
        .checked_mul(columns)
        .ok_or_else(|| Error::Xml(format!("<{what}> dimensions overflow")))?;
    let flat = parse_i32_list(node, expected, what)?;
    let mut matrix = Vec::with_capacity(rows);
    for row in 0..rows {
        matrix.push(flat[row * columns..(row + 1) * columns].to_vec());
    }
    Ok(matrix)
}

pub(crate) fn first_element_child<'a, 'input>(node: Node<'a, 'input>) -> Result<Node<'a, 'input>> {
    node.children()
        .find(|child| child.is_element())
        .ok_or_else(|| Error::Xml(format!("<{}> has no child element", node.tag_name().name())))
}

pub(crate) fn element_children_named<'a, 'input>(
    node: Node<'a, 'input>,
    name: &'static str,
) -> Vec<Node<'a, 'input>> {
    node.children()
        .filter(|child| child.is_element() && child.tag_name().name() == name)
        .collect()
}
