//! Small XML helpers used for maps, unit type tables, states and traces.
//!
//! The Java master uses JDOM. We only need a read-only DOM for files produced by
//! JDOM/the GUI and a tiny writer that reproduces `util.XMLWriter` formatting.

use crate::error::{Error, Result};
use roxmltree::Node;

pub fn parse(input: &str) -> Result<roxmltree::Document<'_>> {
    Ok(roxmltree::Document::parse(input)?)
}

pub fn root<'a, 'input>(doc: &'a roxmltree::Document<'input>) -> Node<'a, 'input> {
    doc.root_element()
}

pub fn attr<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Option<&'a str> {
    node.attribute(name)
}

pub fn req_attr<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Result<&'a str> {
    node.attribute(name).ok_or_else(|| {
        Error::Xml(format!(
            "missing attribute '{name}' on <{}>",
            node.tag_name().name()
        ))
    })
}

pub fn attr_i32(node: Node<'_, '_>, name: &str) -> Result<i32> {
    parse_i32(req_attr(node, name)?, name)
}

pub fn attr_i32_default(node: Node<'_, '_>, name: &str, default: i32) -> Result<i32> {
    match node.attribute(name) {
        Some(v) => parse_i32(v, name),
        None => Ok(default),
    }
}

pub fn attr_i64(node: Node<'_, '_>, name: &str) -> Result<i64> {
    let v = req_attr(node, name)?;
    v.parse::<i64>()
        .map_err(|_| Error::Xml(format!("attribute '{name}' is not an integer: {v}")))
}

pub fn attr_bool(node: Node<'_, '_>, name: &str) -> Result<bool> {
    let v = req_attr(node, name)?;
    match v {
        "true" | "TRUE" | "True" => Ok(true),
        "false" | "FALSE" | "False" => Ok(false),
        _ => Err(Error::Xml(format!(
            "attribute '{name}' is not a boolean: {v}"
        ))),
    }
}

fn parse_i32(v: &str, name: &str) -> Result<i32> {
    v.trim()
        .parse::<i32>()
        .map_err(|_| Error::Xml(format!("attribute '{name}' is not an integer: {v}")))
}

pub fn child<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Option<Node<'a, 'input>> {
    node.children()
        .find(|c| c.is_element() && c.tag_name().name() == name)
}

pub fn req_child<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Result<Node<'a, 'input>> {
    child(node, name).ok_or_else(|| {
        Error::Xml(format!(
            "missing child <{name}> in <{}>",
            node.tag_name().name()
        ))
    })
}

pub fn element_children<'a, 'input>(
    node: Node<'a, 'input>,
) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children().filter(|c| c.is_element())
}

pub fn text(node: Node<'_, '_>) -> String {
    let mut out = String::new();
    for c in node.children() {
        if c.is_text() {
            if let Some(t) = c.text() {
                out.push_str(t);
            }
        }
    }
    out
}

/// Reproduces `util.XMLWriter` (2-space indentation, one tag per line).
pub struct XmlWriter {
    out: String,
    indent: usize,
    line_separator: &'static str,
}

impl Default for XmlWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl XmlWriter {
    pub fn new() -> Self {
        XmlWriter {
            out: String::new(),
            indent: 0,
            line_separator: "\n",
        }
    }

    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push(' ');
        }
    }

    pub fn open(&mut self, tag: &str) {
        self.write_indent();
        self.out.push('<');
        self.out.push_str(tag);
        self.out.push('>');
        self.out.push_str(self.line_separator);
        self.indent += 2;
    }

    pub fn open_attrs(&mut self, tag: &str, attrs: &str) {
        self.write_indent();
        self.out.push('<');
        self.out.push_str(tag);
        self.out.push(' ');
        self.out.push_str(attrs);
        self.out.push('>');
        self.out.push_str(self.line_separator);
        self.indent += 2;
    }

    pub fn value(&mut self, tag: &str, value: &str) {
        self.write_indent();
        self.out.push('<');
        self.out.push_str(tag);
        self.out.push('>');
        self.out.push_str(value);
        self.out.push_str("</");
        self.out.push_str(tag);
        self.out.push('>');
        self.out.push_str(self.line_separator);
    }

    pub fn close(&mut self, tag: &str) {
        self.indent = self.indent.saturating_sub(2);
        self.write_indent();
        self.out.push_str("</");
        self.out.push_str(tag);
        self.out.push('>');
        self.out.push_str(self.line_separator);
    }

    pub fn raw(&mut self, s: &str) {
        self.out.push_str(s);
    }

    pub fn into_string(self) -> String {
        self.out
    }

    pub fn as_str(&self) -> &str {
        &self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_matches_java_layout() {
        let mut w = XmlWriter::new();
        w.open("root");
        w.value("terrain", "01");
        w.open_attrs("child", "a=\"1\"");
        w.close("child");
        w.close("root");
        assert_eq!(
            w.into_string(),
            "<root>\n  <terrain>01</terrain>\n  <child a=\"1\">\n  </child>\n</root>\n"
        );
    }
}
