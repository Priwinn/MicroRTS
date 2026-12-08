use microrts::observation::PartiallyObservableGameState;
use microrts::units::{Unit, UnitTypeTable, VERSION_ORIGINAL};
use microrts::{GameState, PhysicalGameState, Player};

fn fixture() -> (GameState, UnitTypeTable) {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let mut pgs = PhysicalGameState::new(10, 10);
    pgs.add_player(Player::new(0, 5)).unwrap();
    pgs.add_player(Player::new(1, 5)).unwrap();
    // Player 0 worker at (2,2), visible enemy at (3,3), hidden enemy at (9,9).
    pgs.add_unit(Unit::new(0, 3, 1, 2, 2, 0)).unwrap();
    pgs.add_unit(Unit::new(1, 3, 1, 3, 3, 0)).unwrap();
    pgs.add_unit(Unit::new(1, 3, 1, 9, 9, 0)).unwrap();
    pgs.set_terrain(1, 1, 1);
    (GameState::new(pgs, utt.clone()), utt)
}

#[test]
fn fully_observable_layers() {
    let (gs, _) = fixture();
    let obs = gs.get_vector_observation(0);
    assert_eq!(obs.len(), 6);
    assert_eq!(obs[0].len(), 10);
    assert_eq!(obs[0][0].len(), 10);

    assert_eq!(obs[0][2][2], 1); // hit points
    assert_eq!(obs[1][2][2], 0); // carried resources
    assert_eq!(obs[2][2][2], 1); // own player
    assert_eq!(obs[2][3][3], 2); // opponent relative to player 0
    assert_eq!(obs[3][2][2], 4); // Worker ID 3 + 1
    assert_eq!(obs[4][2][2], 0); // no action
    assert_eq!(obs[5][1][1], 1); // wall

    let obs1 = gs.get_vector_observation(1);
    assert_eq!(obs1[2][2][2], 2); // player 1 sees player 0 as opponent
    assert_eq!(obs1[2][3][3], 1);
}

#[test]
fn partial_observation_removes_hidden_enemies_and_layers_visibility() {
    let (gs, _) = fixture();
    let po = PartiallyObservableGameState::new(&gs, 0);
    assert_eq!(po.get_units().len(), 2, "hidden enemy is removed");
    assert!(po.observable(3, 3));
    assert!(!po.observable(9, 9));

    let obs = po.get_vector_observation(0);
    assert_eq!(obs.len(), 8);
    assert_eq!(obs[0][3][3], 1); // visible enemy hp
    assert_eq!(obs[6][2][2], 1); // own visibility layer 6
    assert_eq!(obs[6][3][3], 1); // worker sight radius 3 covers (3,3)
    assert_eq!(obs[6][9][9], 0); // not visible
                                 // Layer 7 is visibility from the visible enemy (sight radius 3).
    assert_eq!(obs[7][3][3], 1);
    assert_eq!(obs[7][9][9], 0);
}

#[test]
fn flat_full_observation_matches_nested() {
    let (gs, _) = fixture();
    for player in 0..2 {
        let nested = gs.get_vector_observation(player);
        let flat = gs.get_vector_observation_flat(player);
        assert_eq!(flat.len(), nested.len());
        for (feature, rows) in nested.iter().enumerate() {
            let expected: Vec<i32> = rows.iter().flat_map(|row| row.iter().copied()).collect();
            assert_eq!(flat[feature], expected, "player {player} feature {feature}");
        }
    }
}

#[test]
fn flat_partial_observation_matches_nested() {
    let (gs, _) = fixture();
    let po = PartiallyObservableGameState::new(&gs, 0);
    for player in 0..2 {
        let nested = po.get_vector_observation(player);
        let flat = po.get_vector_observation_flat(player);
        assert_eq!(flat.len(), nested.len());
        for (feature, rows) in nested.iter().enumerate() {
            let expected: Vec<i32> = rows.iter().flat_map(|row| row.iter().copied()).collect();
            assert_eq!(flat[feature], expected, "player {player} feature {feature}");
        }
    }
}

#[test]
fn partial_clone_filters_again() {
    let (gs, _) = fixture();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let clone = po.clone();
    assert_eq!(clone.observer, 0);
    assert_eq!(clone.get_units().len(), 2);
    assert!(!clone.observable(9, 9));
}
