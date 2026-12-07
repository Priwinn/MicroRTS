use microrts::action::{PlayerAction, UnitAction, TYPE_MOVE, TYPE_PRODUCE};
use microrts::units::{UnitTypeTable, VERSION_ORIGINAL};
use microrts::{GameState, PhysicalGameState};
use std::path::Path;

fn repo(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(path)
        .to_string_lossy()
        .to_string()
}

#[test]
fn state_xml_and_json_round_trip_with_actions() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let pgs = PhysicalGameState::load(&repo("maps/8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let worker = gs.get_unit(8).unwrap().clone();
    let base = gs.get_unit(6).unwrap().clone();
    let mut pa = PlayerAction::new();
    pa.add_unit_action(worker, UnitAction::with_parameter(TYPE_MOVE, 0));
    pa.add_unit_action(
        base,
        UnitAction::with_unit_type(TYPE_PRODUCE, 1, 3),
    );
    gs.issue_safe(&mut pa).unwrap();

    let json = gs.to_json(true, false);
    let from_json = GameState::from_json_str(&json, &utt).unwrap();
    assert!(gs.equals(&from_json), "JSON state round trip");

    let xml = gs.to_xml(true, true);
    let from_xml = GameState::from_xml_str(&xml, &utt).unwrap();
    assert!(gs.equals(&from_xml), "XML state round trip");

    assert!(json.contains("\"unitType\":\"Worker\""));
    assert!(xml.contains("<unitAction ID=\""));
    assert!(xml.contains("parameter=\"1\""));
}

#[test]
fn state_json_respects_java_defaults() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let pgs = PhysicalGameState::load(&repo("maps/8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    gs.time = 17;
    let json = gs.to_json(true, false);
    let parsed = GameState::from_json_str(&json, &utt).unwrap();
    assert_eq!(parsed.time, 17);
    assert!(parsed.unit_actions.is_empty());
    assert_eq!(parsed.pgs().units.len(), 6);
}
