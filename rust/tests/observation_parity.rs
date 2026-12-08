use microrts_core::{
    Direction, GameState, PartiallyObservableGameState, PhysicalGameState, Player, PlayerAction,
    Unit, UnitAction, UnitTypeTable, VectorObservation, TERRAIN_WALL,
};

fn flatten(observation: &VectorObservation) -> String {
    observation
        .iter()
        .flat_map(|feature| feature.iter().flat_map(|row| row.iter()))
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn full_and_partial_observations_match_java_vector_layers() {
    let unit_types = UnitTypeTable::new();
    let mut pgs = PhysicalGameState::new(8, 8).unwrap();
    pgs.set_terrain(5, 5, TERRAIN_WALL).unwrap();
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    pgs.add_unit(Unit::new(0, 0, unit_types.unit_type(3).unwrap(), 1, 1, 0))
        .unwrap();
    pgs.add_unit(Unit::new(1, 1, unit_types.unit_type(3).unwrap(), 3, 1, 0))
        .unwrap();
    pgs.add_unit(Unit::new(2, 1, unit_types.unit_type(3).unwrap(), 7, 7, 0))
        .unwrap();
    pgs.add_unit(Unit::new(3, -1, unit_types.unit_type(0).unwrap(), 2, 2, 10))
        .unwrap();
    let mut state = GameState::new(pgs, unit_types);
    let mut action = PlayerAction::new();
    action.add_unit_action(
        0,
        UnitAction::Move {
            direction: Direction::Right,
        },
    );
    state.issue_safe(&mut action).unwrap();

    let partial = PartiallyObservableGameState::new(&state, 0).unwrap();
    let expected: Vec<_> = include_str!("fixtures/java_observations.csv")
        .lines()
        .collect();
    assert_eq!(expected.len(), 2);
    assert_eq!(
        format!("full={}", flatten(&state.vector_observation(0).unwrap())),
        expected[0]
    );
    assert_eq!(
        format!(
            "partial={}",
            flatten(&partial.vector_observation(0).unwrap())
        ),
        expected[1]
    );
}
