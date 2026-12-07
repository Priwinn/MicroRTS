//! Map, trace and unit-type file loading for the microRTS core.
//!
//! The core crate intentionally knows nothing about the filesystem or zip
//! archives. This crate wraps it with the on-disk formats used by the Java
//! reference implementation.

use microrts_core::{Error, PhysicalGameState, Result, Trace, UnitTypeTable};
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use zip::ZipArchive;

fn io_error(path: &Path, error: std::io::Error) -> Error {
    Error::Io(format!("{}: {error}", path.display()))
}

/// Load an XML map with the provided unit type table.
pub fn load_map(path: impl AsRef<Path>, utt: &UnitTypeTable) -> Result<PhysicalGameState> {
    let path = path.as_ref();
    let data = fs::read_to_string(path).map_err(|error| io_error(path, error))?;
    PhysicalGameState::from_xml_str(&data, utt)
}

/// Load an XML map with the default (v1) unit type table.
pub fn load_map_default(path: impl AsRef<Path>) -> Result<PhysicalGameState> {
    load_map(path, &UnitTypeTable::default())
}

/// Load a trace from a zip archive, reading the first entry exactly like
/// `Trace.fromZip`.
pub fn load_trace_zip(path: impl AsRef<Path>) -> Result<Trace> {
    let path = path.as_ref();
    let data = fs::read(path).map_err(|error| io_error(path, error))?;
    let mut archive = ZipArchive::new(Cursor::new(data))
        .map_err(|error| Error::Io(format!("{}: {error}", path.display())))?;
    if archive.is_empty() {
        return Err(Error::Io(format!(
            "{}: zip archive has no entries",
            path.display()
        )));
    }
    let mut entry = archive
        .by_index(0)
        .map_err(|error| Error::Io(format!("{}: {error}", path.display())))?;
    let mut bytes = Vec::with_capacity(entry.size() as usize);
    entry
        .read_to_end(&mut bytes)
        .map_err(|error| io_error(path, error))?;
    Trace::from_xml_bytes(&bytes)
}

/// Load a trace from an uncompressed XML file.
pub fn load_trace_xml(path: impl AsRef<Path>) -> Result<Trace> {
    let path = path.as_ref();
    let data = fs::read(path).map_err(|error| io_error(path, error))?;
    Trace::from_xml_bytes(&data)
}

/// Load either a zipped or plain XML trace based on the extension.
pub fn load_trace(path: impl AsRef<Path>) -> Result<Trace> {
    let path = path.as_ref();
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("zip") => load_trace_zip(path),
        _ => load_trace_xml(path),
    }
}

/// Load a JSON unit type table.
pub fn load_utt_json(path: impl AsRef<Path>) -> Result<UnitTypeTable> {
    let path = path.as_ref();
    let data = fs::read_to_string(path).map_err(|error| io_error(path, error))?;
    UnitTypeTable::from_json_str(&data)
}

/// Load a XML unit type table.
pub fn load_utt_xml(path: impl AsRef<Path>) -> Result<UnitTypeTable> {
    let path = path.as_ref();
    let data = fs::read_to_string(path).map_err(|error| io_error(path, error))?;
    UnitTypeTable::from_xml_str(&data)
}

/// Recursively collect files with the given extension, sorted for determinism.
pub fn collect_files(root: impl AsRef<Path>, extension: &str) -> Vec<PathBuf> {
    fn visit(dir: &Path, extension: &str, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .collect();
        paths.sort();
        for path in paths {
            if path.is_dir() {
                visit(&path, extension, out);
            } else if path.extension().and_then(|value| value.to_str()) == Some(extension) {
                out.push(path);
            }
        }
    }

    let mut files = Vec::new();
    visit(root.as_ref(), extension, &mut files);
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repository_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn assert_same_pgs(a: &PhysicalGameState, b: &PhysicalGameState) {
        assert_eq!(a.get_width(), b.get_width(), "width");
        assert_eq!(a.get_height(), b.get_height(), "height");
        assert_eq!(a.terrain_string(), b.terrain_string(), "terrain");
        assert_eq!(a.get_players().len(), b.get_players().len(), "player count");
        for (left, right) in a.get_players().iter().zip(b.get_players()) {
            assert_eq!(left.id, right.id, "player id");
            assert_eq!(left.resources, right.resources, "player resources");
        }
        assert_eq!(a.get_units().len(), b.get_units().len(), "unit count");
        for (left, right) in a.get_units().iter().zip(b.get_units()) {
            assert_eq!(left, right, "unit");
        }
    }

    #[test]
    fn loads_every_map() {
        let maps = collect_files(repository_root().join("maps"), "xml");
        assert_eq!(maps.len(), 140, "expected 140 maps, found {}", maps.len());
        let utt = UnitTypeTable::default();
        for map in maps {
            load_map(&map, &utt).unwrap_or_else(|error| panic!("{}: {error}", map.display()));
        }
    }

    #[test]
    fn xml_maps_round_trip() {
        let utt = UnitTypeTable::default();
        for map in collect_files(repository_root().join("maps"), "xml") {
            let pgs =
                load_map(&map, &utt).unwrap_or_else(|error| panic!("{}: {error}", map.display()));
            let round_tripped = PhysicalGameState::from_xml_str(&pgs.to_xml(&utt), &utt)
                .unwrap_or_else(|error| panic!("{}: {error}", map.display()));
            assert_same_pgs(&pgs, &round_tripped);
        }
    }

    #[test]
    fn default_utt_xml_round_trips() {
        let utt = UnitTypeTable::default();
        let parsed = UnitTypeTable::from_xml_str(&utt.to_xml()).expect("round-trip UTT");
        assert_eq!(utt, parsed);
    }

    #[test]
    fn loads_every_trace() {
        let traces = collect_files(repository_root().join("data/traces"), "zip");
        assert_eq!(
            traces.len(),
            280,
            "expected 280 traces, found {}",
            traces.len()
        );
        for trace in traces {
            load_trace_zip(&trace).unwrap_or_else(|error| panic!("{}: {error}", trace.display()));
        }
    }

    #[test]
    fn xml_traces_round_trip() {
        for path in collect_files(repository_root().join("data/traces"), "zip") {
            let trace =
                load_trace_zip(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let reparsed = Trace::from_xml_str(&trace.to_xml())
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            assert_eq!(trace.get_unit_type_table(), reparsed.get_unit_type_table());
            assert_eq!(trace.get_entries().len(), reparsed.get_entries().len());
            for (left, right) in trace.get_entries().iter().zip(reparsed.get_entries()) {
                assert_eq!(left.time, right.time, "entry time in {}", path.display());
                assert_same_pgs(&left.pgs, &right.pgs);
                assert_eq!(
                    left.actions.len(),
                    right.actions.len(),
                    "action count at time {} in {}",
                    left.time,
                    path.display()
                );
                for (a, b) in left.actions.iter().zip(&right.actions) {
                    assert_eq!(a.unit_id, b.unit_id);
                    assert_eq!(a.action, b.action);
                }
            }
        }
    }
}
