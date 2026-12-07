//! A tiny DOM-like XML reader used by the map, trace and unit-type parsers.
//!
//! The Java implementation uses JDOM. We only need a small subset of that
//! functionality: element names, attributes, direct text and ordered children.

use crate::error::{Error, Result};
use quick_xml::events::Event;
use quick_xml::Reader;

#[derive(Clone, Debug, Default)]
pub struct XmlNode {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub text: String,
    pub children: Vec<XmlNode>,
}

impl XmlNode {
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    pub fn required_attr(&self, name: &str) -> Result<&str> {
        self.attr(name)
            .ok_or_else(|| Error::Xml(format!("missing attribute '{name}' on <{}>", self.name)))
    }

    pub fn int_attr(&self, name: &str) -> Result<i32> {
        let raw = self.required_attr(name)?;
        raw.trim()
            .parse::<i32>()
            .map_err(|_| Error::Xml(format!("invalid integer '{raw}' for attribute '{name}'")))
    }

    pub fn i64_attr(&self, name: &str) -> Result<i64> {
        let raw = self.required_attr(name)?;
        raw.trim()
            .parse::<i64>()
            .map_err(|_| Error::Xml(format!("invalid integer '{raw}' for attribute '{name}'")))
    }

    pub fn bool_attr(&self, name: &str) -> Result<bool> {
        Ok(self
            .required_attr(name)?
            .trim()
            .eq_ignore_ascii_case("true"))
    }

    pub fn child(&self, name: &str) -> Option<&XmlNode> {
        self.children.iter().find(|child| child.name == name)
    }

    pub fn required_child(&self, name: &str) -> Result<&XmlNode> {
        self.child(name)
            .ok_or_else(|| Error::Xml(format!("missing child <{name}> in <{}>", self.name)))
    }

    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a XmlNode> {
        self.children.iter().filter(move |child| child.name == name)
    }

    pub fn trimmed_text(&self) -> &str {
        self.text.trim()
    }
}

/// Parse an entire XML document into an [`XmlNode`] tree.
pub fn parse_xml(input: &[u8]) -> Result<XmlNode> {
    let mut reader = Reader::from_reader(input);
    reader.config_mut().trim_text(false);
    let mut buf = Vec::new();
    let mut stack: Vec<XmlNode> = Vec::new();
    let mut root: Option<XmlNode> = None;

    loop {
        match reader.read_event_into(&mut buf)? {
            Event::Start(e) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                let mut node = XmlNode {
                    name,
                    ..XmlNode::default()
                };
                collect_attrs(&e, &mut node)?;
                stack.push(node);
            }
            Event::Empty(e) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                let mut node = XmlNode {
                    name,
                    ..XmlNode::default()
                };
                collect_attrs(&e, &mut node)?;
                attach_node(&mut stack, &mut root, node);
            }
            Event::End(_) => {
                let node = stack
                    .pop()
                    .ok_or_else(|| Error::Xml("unexpected closing tag".to_string()))?;
                attach_node(&mut stack, &mut root, node);
            }
            Event::Text(e) => {
                if let Some(node) = stack.last_mut() {
                    node.text.push_str(&e.unescape()?);
                }
            }
            Event::CData(e) => {
                if let Some(node) = stack.last_mut() {
                    node.text.push_str(&String::from_utf8_lossy(e.as_ref()));
                }
            }
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }

    if !stack.is_empty() {
        return Err(Error::Xml("unclosed XML element".to_string()));
    }
    root.ok_or_else(|| Error::Xml("empty XML document".to_string()))
}

fn collect_attrs(e: &quick_xml::events::BytesStart<'_>, node: &mut XmlNode) -> Result<()> {
    for attr in e.attributes() {
        let attr = attr?;
        let key = String::from_utf8_lossy(attr.key.as_ref()).into_owned();
        let value = attr.unescape_value()?.into_owned();
        node.attrs.push((key, value));
    }
    Ok(())
}

fn attach_node(stack: &mut Vec<XmlNode>, root: &mut Option<XmlNode>, node: XmlNode) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    } else if root.is_none() {
        *root = Some(node);
    }
}

pub fn escape_text(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub fn escape_attr(value: &str) -> String {
    escape_text(value)
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Convenience builder for serialising XML in the same shape as `XMLWriter`.
pub struct XmlOut {
    out: String,
    indent: usize,
}

impl XmlOut {
    pub fn new() -> Self {
        Self {
            out: String::new(),
            indent: 0,
        }
    }

    pub fn tag(&mut self, name: &str) {
        self.tag_with_attrs(name, &[]);
    }

    pub fn tag_with_attrs(&mut self, name: &str, attrs: &[(&str, String)]) {
        self.write_indent();
        self.out.push('<');
        self.out.push_str(name);
        for (key, value) in attrs {
            self.out.push(' ');
            self.out.push_str(key);
            self.out.push_str("=\"");
            self.out.push_str(&escape_attr(value));
            self.out.push('"');
        }
        self.out.push_str(">\n");
        self.indent += 1;
    }

    pub fn tag_text(&mut self, name: &str, text: &str) {
        self.write_indent();
        self.out.push('<');
        self.out.push_str(name);
        self.out.push('>');
        self.out.push_str(&escape_text(text));
        self.out.push_str("</");
        self.out.push_str(name);
        self.out.push_str(">\n");
    }

    pub fn close(&mut self, name: &str) {
        self.indent = self.indent.saturating_sub(1);
        self.write_indent();
        self.out.push_str("</");
        self.out.push_str(name);
        self.out.push_str(">\n");
    }

    /// Append an already-serialized XML fragment at the current indentation.
    pub fn raw(&mut self, xml: &str) {
        for line in xml.lines() {
            self.write_indent();
            self.out.push_str(line);
            self.out.push('\n');
        }
    }

    pub fn into_string(self) -> String {
        self.out
    }

    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
    }
}

impl Default for XmlOut {
    fn default() -> Self {
        Self::new()
    }
}
