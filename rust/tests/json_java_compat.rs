use microrts_core::{Direction, GameState, UnitAction, UnitTypeTable, TERRAIN_WALL};

#[test]
fn imports_state_json_from_the_java_serializer() {
    let state = GameState::from_json(
        include_str!("fixtures/java_state.json"),
        UnitTypeTable::new(),
    )
    .unwrap();

    assert_eq!(state.time(), 1);
    assert_eq!(
        (
            state.physical_game_state().width(),
            state.physical_game_state().height()
        ),
        (4, 3)
    );
    assert_eq!(state.physical_game_state().players()[0].resources, 7);
    assert_eq!(state.physical_game_state().players()[1].resources, 2);
    assert_eq!(
        state.physical_game_state().terrain_at(3, 0),
        Some(TERRAIN_WALL)
    );
    assert_eq!(state.unit(10).unwrap().x, 1);
    assert_eq!(
        state.unit_action(10),
        Some(&UnitAction::Move {
            direction: Direction::Right
        })
    );
    assert_eq!(state.action_assignment(10).unwrap().time, 0);
}
