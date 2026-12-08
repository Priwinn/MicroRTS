use std::path::{Path, PathBuf};

use microrts_core::{PhysicalGameState, UnitTypeTable};

fn collect_xml_maps(directory: &Path, maps: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).expect("map directory should be readable") {
        let entry = entry.expect("directory entry should be readable");
        let path = entry.path();
        if path.is_dir() {
            collect_xml_maps(&path, maps);
        } else if path.extension().is_some_and(|extension| extension == "xml") {
            maps.push(path);
        }
    }
}

#[test]
fn every_checked_in_java_map_loads_in_rust() {
    let maps_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("maps");
    let mut maps = Vec::new();
    collect_xml_maps(&maps_root, &mut maps);
    assert!(
        !maps.is_empty(),
        "the repository map fixtures should be present"
    );

    let unit_types = UnitTypeTable::new();
    for path in &maps {
        let state = PhysicalGameState::load(path, &unit_types)
            .unwrap_or_else(|error| panic!("failed to load {}: {error}", path.display()));
        assert_eq!(
            state.terrain().len(),
            state.width() * state.height(),
            "{}",
            path.display()
        );
    }
}
