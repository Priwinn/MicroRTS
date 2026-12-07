use microrts::units::{UnitTypeTable, VERSION_ORIGINAL};
use microrts::PhysicalGameState;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap()
}

fn collect_xml(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            collect_xml(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("xml") {
            out.push(path);
        }
    }
}

#[test]
fn every_map_loads() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let maps = repo_root().join("maps");
    let mut files = Vec::new();
    collect_xml(&maps, &mut files);
    assert!(
        files.len() >= 140,
        "expected at least 140 maps, found {}",
        files.len()
    );

    for file in &files {
        let pgs = PhysicalGameState::load(file.to_str().unwrap(), &utt)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", file.display()));
        assert!(pgs.width() > 0, "{}: width", file.display());
        assert!(pgs.height() > 0, "{}: height", file.display());
        assert_eq!(
            pgs.terrain().len(),
            (pgs.width() * pgs.height()) as usize,
            "{}: terrain size",
            file.display()
        );
        assert_eq!(pgs.players.len(), 2, "{}: players", file.display());
        for (i, p) in pgs.players.iter().enumerate() {
            assert_eq!(p.id, i as i32, "{}: player order", file.display());
        }
        for u in &pgs.units {
            assert!(u.x >= 0 && u.x < pgs.width(), "{}: unit x", file.display());
            assert!(u.y >= 0 && u.y < pgs.height(), "{}: unit y", file.display());
            assert!(
                pgs.units
                    .iter()
                    .filter(|v| v.x == u.x && v.y == u.y)
                    .count()
                    == 1,
                "{}: duplicate unit position",
                file.display()
            );
        }
        // XML and JSON round trips preserve the observable map.
        let xml = pgs.to_xml(&utt, true, true);
        let from_xml = PhysicalGameState::from_xml_str(&xml, &utt).unwrap();
        assert!(
            pgs.equivalents_including_terrain(&from_xml),
            "{}: XML round trip",
            file.display()
        );

        let json = pgs.to_json(&utt, true, false);
        let from_json = PhysicalGameState::from_json_str(&json, &utt).unwrap();
        assert!(
            pgs.equivalents_including_terrain(&from_json),
            "{}: JSON round trip",
            file.display()
        );
    }
}

#[test]
fn test_unit_type_table_json_loads_and_round_trips() {
    let path = repo_root().join("utts/TestUnitTypeTable.json");
    let data = std::fs::read_to_string(path).unwrap();
    let utt = UnitTypeTable::from_json_str(&data).unwrap();
    assert_eq!(utt.move_conflict_resolution_strategy, 1);
    assert_eq!(utt.unit_types.len(), 7);
    let encoded = utt.to_json_string();
    let parsed = UnitTypeTable::from_json_str(&encoded).unwrap();
    assert_eq!(parsed.unit_types.len(), utt.unit_types.len());
    for (a, b) in utt.unit_types.iter().zip(parsed.unit_types.iter()) {
        assert_eq!(a, b);
    }
}

#[test]
fn unit_type_table_xml_round_trip() {
    for version in [1, 2, 3] {
        for crs in [1, 2, 3] {
            let utt = UnitTypeTable::new(version, crs);
            let xml = utt.to_xml();
            let parsed = UnitTypeTable::from_xml_str(&xml).unwrap();
            assert_eq!(parsed.unit_types.len(), utt.unit_types.len());
            assert_eq!(
                parsed.move_conflict_resolution_strategy,
                utt.move_conflict_resolution_strategy
            );
            for (a, b) in utt.unit_types.iter().zip(parsed.unit_types.iter()) {
                assert_eq!(a, b, "version {version}, crs {crs}, type {}", a.name);
            }
        }
    }
}
