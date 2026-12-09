use std::path::Path;

use microrts::action::{UnitAction, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE};
use microrts_gym::{
    EnvConfig, GymRtsEnv, ObservationLayout, OpponentConfig, UnitActionCmd, VecEnv, FULL_CHANNELS,
    PARTIAL_CHANNELS,
};

fn map_path() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../maps/8x8/basesWorkers8x8.xml")
        .canonicalize()
        .expect("map path")
        .to_string_lossy()
        .into_owned()
}

fn map_path_16() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../maps/16x16/basesWorkers16x16.xml")
        .canonicalize()
        .expect("16x16 map path")
        .to_string_lossy()
        .into_owned()
}

fn env_config() -> EnvConfig {
    EnvConfig {
        map_path: map_path(),
        max_steps: 200,
        ..EnvConfig::default()
    }
}

fn zero_action(env: &GymRtsEnv) -> Vec<i32> {
    vec![0; env.height() * env.width() * env.action_dim()]
}

fn first_source_cell(env: &GymRtsEnv) -> usize {
    env.source_mask()
        .iter()
        .position(|value| *value == 1)
        .expect("at least one idle unit")
}

#[test]
fn observation_and_mask_shapes() {
    let mut env = GymRtsEnv::new(env_config()).expect("env");
    let obs = env.reset();
    assert_eq!(obs.shape(), (8, 8, FULL_CHANNELS));
    assert_eq!(obs.as_slice().len(), 8 * 8 * FULL_CHANNELS);
    assert_eq!(env.action_dims(), [6, 4, 4, 4, 4, 7, 49]);
    assert_eq!(env.action_mask().len(), 8 * 8 * env.action_dim());
    assert!(env.source_mask().contains(&1));
}

#[test]
fn noop_step_advances_time() {
    let mut env = GymRtsEnv::new(env_config()).expect("env");
    env.reset();
    let action = zero_action(&env);
    let result = env.step_grid(&action).expect("step");
    assert!(!result.terminated);
    assert!(!result.truncated);
    assert_eq!(result.info.invalid_actions, 0);
    assert!(result.info.time > 0);
}

#[test]
fn legal_move_decodes_to_an_issued_action() {
    let mut env = GymRtsEnv::new(env_config()).expect("env");
    env.reset();
    let cell = first_source_cell(&env);
    let dim = env.action_dim();
    let mask = env.action_mask();
    let direction = (0..4)
        .find(|direction| mask[cell * dim + 6 + direction] == 1)
        .expect("at least one legal move");
    let mut action = zero_action(&env);
    action[cell * dim] = TYPE_MOVE;
    action[cell * dim + 6] = direction as i32;
    let result = env.step_grid(&action).expect("step");
    assert_eq!(result.info.invalid_actions, 0);
    assert!(result.info.issued_actions >= 1);
}

#[test]
fn unit_action_api_steps_without_invalid_actions() {
    let mut env = GymRtsEnv::new(env_config()).expect("env");
    env.reset();
    let cell = first_source_cell(&env);
    let x = (cell % env.width()) as i32;
    let y = (cell / env.width()) as i32;
    let unit = env
        .game_state()
        .pgs()
        .get_unit_at(x, y)
        .expect("unit at source cell")
        .clone();
    let actions = unit.get_unit_actions(env.game_state().pgs(), env.game_state().utt(), 10);
    let action = actions
        .iter()
        .find(|action| action.action_type != TYPE_NONE)
        .cloned()
        .unwrap_or_else(|| UnitAction::none(10));
    let result = env
        .step_units(&[UnitActionCmd::new(unit.slot, action)])
        .expect("step");
    assert_eq!(result.info.invalid_actions, 0);
}

#[test]
fn partial_observation_appends_visibility_planes() {
    let mut config = env_config();
    config.partial_obs = true;
    let mut env = GymRtsEnv::new(config).expect("env");
    let obs = env.reset();
    assert_eq!(obs.channels, PARTIAL_CHANNELS);
    let layout = ObservationLayout::new(7, true);
    let visibility = (0..8)
        .flat_map(|y| (0..8).map(move |x| (x, y)))
        .filter(|(x, y)| obs.get(*x, *y, layout.visibility_offset) == 1)
        .count();
    assert!(visibility > 0);
}

#[test]
fn partial_observation_does_not_encode_hidden_units() {
    let mut config = env_config();
    config.map_path = map_path_16();
    config.partial_obs = true;
    let mut env = GymRtsEnv::new(config).expect("env");
    env.reset();
    let layout = ObservationLayout::new(7, true);
    let hidden = env
        .game_state()
        .pgs()
        .units
        .iter()
        .find(|unit| unit.player > 0 && !env.game_state().observable_in_po(0, unit.x, unit.y))
        .cloned();
    let Some(hidden) = hidden else {
        panic!("expected an initially hidden enemy unit on the 16x16 map");
    };
    let obs = env.observation();
    for channel in 0..layout.terrain_offset {
        assert_eq!(
            obs.get(hidden.x as usize, hidden.y as usize, channel),
            0,
            "channel {channel} leaks hidden unit at ({}, {})",
            hidden.x,
            hidden.y
        );
    }
}

#[test]
fn scripted_opponent_and_truncation() {
    let mut config = env_config();
    config.max_steps = 12;
    config.opponent = OpponentConfig::Scripted("ai.abstraction.WorkerRush".to_string());
    let mut env = GymRtsEnv::new(config).expect("env");
    env.reset();
    let action = zero_action(&env);
    let mut result = None;
    for _ in 0..12 {
        result = Some(env.step_grid(&action).expect("step"));
    }
    let result = result.expect("at least one step");
    assert!(result.truncated || result.terminated);
    assert!(env.is_done());
    assert!(env.step_grid(&action).is_err());
}

#[test]
fn compact_gym_action_steps() {
    let mut env = GymRtsEnv::new(env_config()).expect("env");
    env.reset();
    let cell = first_source_cell(&env);
    let dim = env.action_dim();
    let mask = env.action_mask();
    let direction = (0..4)
        .find(|direction| mask[cell * dim + 6 + direction] == 1)
        .expect("at least one legal move");
    let mut action = vec![0; env.height() * env.width() * 7];
    action[cell * 7] = TYPE_MOVE;
    action[cell * 7 + 1] = direction as i32;
    let result = env.step_compact(&action).expect("step");
    assert_eq!(result.info.invalid_actions, 0);
    assert!(result.info.issued_actions >= 1);
}

#[test]
fn produce_reward_is_accounted() {
    let mut env = GymRtsEnv::new(env_config()).expect("env");
    env.reset();
    let base = env
        .game_state()
        .pgs()
        .units
        .iter()
        .find(|unit| {
            unit.player == 0
                && env
                    .game_state()
                    .utt()
                    .get_unit_type(unit.type_id)
                    .is_some_and(|unit_type| unit_type.name == "Base")
        })
        .expect("agent base")
        .clone();
    let produce_worker = base
        .get_unit_actions(env.game_state().pgs(), env.game_state().utt(), 10)
        .into_iter()
        .find(|action| {
            action.action_type == TYPE_PRODUCE
                && action.unit_type.is_some_and(|type_id| {
                    env.game_state()
                        .utt()
                        .get_unit_type(type_id)
                        .is_some_and(|unit_type| unit_type.name == "Worker")
                })
        })
        .expect("base can produce a worker");
    let result = env
        .step_units(&[UnitActionCmd::new(base.slot, produce_worker)])
        .expect("step");
    assert!(result.components.produce_worker >= 1.0);
    assert_eq!(result.info.invalid_actions, 0);
}

#[test]
fn vector_env_steps_independent_games() {
    let configs = vec![env_config(), env_config()];
    let mut envs = VecEnv::new(configs).expect("vec env");
    envs.reset_all();
    let actions = envs.envs().iter().map(zero_action).collect::<Vec<_>>();
    let results = envs.step_batch(&actions).expect("batch step");
    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|result| !result.terminated));
    assert_eq!(envs.envs()[0].width(), 8);
}
