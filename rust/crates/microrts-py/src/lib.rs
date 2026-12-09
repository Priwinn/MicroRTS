//! Python bindings for the Rust Gym-RTS environment and AI registry.
//!
//! Module: `microrts_gym._native`.

use microrts::ai::{make_ai_with_utt, AI};
use microrts::error::Error;
use microrts::pgs::PhysicalGameState;
use microrts::state::GameState;
use microrts::units::UnitTypeTable;
use microrts_gym::{
    EnvConfig, GymRtsEnv as RustGymRtsEnv, OpponentConfig, RewardConfig, StepResult,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

type PyStepResult = (Py<PyArray1<u8>>, f32, bool, bool, Py<PyDict>);

fn to_py_err(error: Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn opponent_from_str(name: &str) -> OpponentConfig {
    match name {
        "" | "passive" | "Passive" | "PassiveAI" => OpponentConfig::Passive,
        "external" | "External" => OpponentConfig::External,
        other => OpponentConfig::Scripted(other.to_string()),
    }
}

fn reward_from_weights(weights: Option<Vec<f32>>) -> PyResult<RewardConfig> {
    let Some(weights) = weights else {
        return Ok(RewardConfig::default());
    };
    if weights.len() != 6 {
        return Err(PyRuntimeError::new_err(
            "reward_weights must have 6 values: win_loss, resource, worker, building, attack, combat",
        ));
    }
    Ok(RewardConfig {
        win_loss: weights[0],
        resource_gather: weights[1],
        produce_worker: weights[2],
        produce_building: weights[3],
        attack: weights[4],
        produce_combat: weights[5],
    })
}

fn observation_array(py: Python<'_>, env: &RustGymRtsEnv) -> Py<PyArray1<u8>> {
    env.observation().data.clone().into_pyarray(py).unbind()
}

fn step_info(py: Python<'_>, result: &StepResult) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("time", result.info.time)?;
    info.set_item("winner", result.info.winner)?;
    info.set_item("issued_actions", result.info.issued_actions)?;
    info.set_item("invalid_actions", result.info.invalid_actions)?;
    info.set_item("agent_units", result.info.agent_units)?;
    info.set_item("opponent_units", result.info.opponent_units)?;
    let components = PyDict::new(py);
    components.set_item("win_loss", result.components.win_loss)?;
    components.set_item("resource_gather", result.components.resource_gather)?;
    components.set_item("produce_worker", result.components.produce_worker)?;
    components.set_item("produce_building", result.components.produce_building)?;
    components.set_item("attack", result.components.attack)?;
    components.set_item("produce_combat", result.components.produce_combat)?;
    info.set_item("reward_components", components)?;
    Ok(info.unbind())
}

/// Gym-RTS environment.
#[pyclass(name = "GymRtsEnv", module = "microrts_gym._native", unsendable)]
pub struct PyGymRtsEnv {
    inner: RustGymRtsEnv,
}

#[pymethods]
impl PyGymRtsEnv {
    #[new]
    #[pyo3(signature = (
        map_path,
        *,
        max_steps = 2000,
        partial_obs = false,
        opponent = "passive",
        seed = 0,
        utt_version = 1,
        conflict_policy = 1,
        agent_player = 0,
        reward_weights = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        map_path: String,
        max_steps: u32,
        partial_obs: bool,
        opponent: &str,
        seed: i64,
        utt_version: i32,
        conflict_policy: i32,
        agent_player: i32,
        reward_weights: Option<Vec<f32>>,
    ) -> PyResult<Self> {
        let config = EnvConfig {
            map_path,
            max_steps,
            partial_obs,
            opponent: opponent_from_str(opponent),
            seed,
            utt_version,
            conflict_policy,
            agent_player,
            reward: reward_from_weights(reward_weights)?,
        };
        Ok(Self {
            inner: RustGymRtsEnv::new(config).map_err(to_py_err)?,
        })
    }

    /// Resets the episode and returns the flat observation buffer.
    fn reset(&mut self, py: Python<'_>) -> PyResult<Py<PyArray1<u8>>> {
        self.inner.reset();
        Ok(observation_array(py, &self.inner))
    }

    /// Steps with a flat compact action of length `h*w*7`.
    fn step(&mut self, py: Python<'_>, action: PyReadonlyArray1<i64>) -> PyResult<PyStepResult> {
        let action = action
            .as_array()
            .iter()
            .map(|value| *value as i32)
            .collect::<Vec<_>>();
        let result = self.inner.step_compact(&action).map_err(to_py_err)?;
        let obs = observation_array(py, &self.inner);
        let info = step_info(py, &result)?;
        Ok((
            obs,
            result.reward,
            result.terminated,
            result.truncated,
            info,
        ))
    }

    /// Steps both players with compact actions.
    fn step_both(
        &mut self,
        py: Python<'_>,
        agent_action: PyReadonlyArray1<i64>,
        opponent_action: PyReadonlyArray1<i64>,
    ) -> PyResult<PyStepResult> {
        let agent_action = agent_action
            .as_array()
            .iter()
            .map(|value| *value as i32)
            .collect::<Vec<_>>();
        let opponent_action = opponent_action
            .as_array()
            .iter()
            .map(|value| *value as i32)
            .collect::<Vec<_>>();
        let result = self
            .inner
            .step_compact_both(&agent_action, &opponent_action)
            .map_err(to_py_err)?;
        let obs = observation_array(py, &self.inner);
        let info = step_info(py, &result)?;
        Ok((
            obs,
            result.reward,
            result.terminated,
            result.truncated,
            info,
        ))
    }

    /// Current flat observation buffer.
    fn observation(&self, py: Python<'_>) -> Py<PyArray1<u8>> {
        observation_array(py, &self.inner)
    }

    /// Flat action mask, `h*w*sum(action_dims)`.
    fn action_mask(&self, py: Python<'_>) -> Py<PyArray1<u8>> {
        self.inner.action_mask().to_vec().into_pyarray(py).unbind()
    }

    /// Per-cell source mask, `h*w`.
    fn source_mask(&self, py: Python<'_>) -> Py<PyArray1<u8>> {
        self.inner.source_mask().to_vec().into_pyarray(py).unbind()
    }

    #[getter]
    fn height(&self) -> usize {
        self.inner.height()
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.width()
    }

    #[getter]
    fn channels(&self) -> usize {
        self.inner.observation().channels
    }

    #[getter]
    fn observation_shape(&self) -> (usize, usize, usize) {
        self.inner.observation().shape()
    }

    #[getter]
    fn action_dims(&self) -> Vec<usize> {
        self.inner.action_dims().to_vec()
    }

    #[getter]
    fn action_dim(&self) -> usize {
        self.inner.action_dim()
    }

    #[getter]
    fn steps(&self) -> u32 {
        self.inner.steps()
    }

    #[getter]
    fn done(&self) -> bool {
        self.inner.is_done()
    }

    #[getter]
    fn time(&self) -> i32 {
        self.inner.game_state().get_time()
    }

    #[getter]
    fn winner(&self) -> i32 {
        self.inner.game_state().winner()
    }
}

/// A scripted microRTS agent.
#[pyclass(name = "Agent", module = "microrts_gym._native", unsendable)]
pub struct PyAgent {
    inner: Box<dyn AI>,
    name: String,
}

#[pymethods]
impl PyAgent {
    #[new]
    #[pyo3(signature = (name, seed = 0, utt_version = 1))]
    fn new(name: &str, seed: i64, utt_version: i32) -> PyResult<Self> {
        let utt = UnitTypeTable::new(utt_version, 1);
        let inner = make_ai_with_utt(name, seed, &utt).map_err(to_py_err)?;
        Ok(Self {
            inner,
            name: name.to_string(),
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Runs a match against another registered agent and returns the result.
    #[pyo3(signature = (other, map_path, max_cycles = 5000, seed = 0, utt_version = 1))]
    fn run_match(
        &self,
        py: Python<'_>,
        other: &str,
        map_path: &str,
        max_cycles: i32,
        seed: i64,
        utt_version: i32,
    ) -> PyResult<PyObject> {
        run_match_impl(
            &self.name,
            other,
            map_path,
            max_cycles,
            seed,
            utt_version,
            py,
        )
    }
}

fn run_match_impl(
    agent1: &str,
    agent2: &str,
    map_path: &str,
    max_cycles: i32,
    seed: i64,
    utt_version: i32,
    py: Python<'_>,
) -> PyResult<PyObject> {
    let utt = UnitTypeTable::new(utt_version, 1);
    let pgs = PhysicalGameState::load(map_path, &utt).map_err(to_py_err)?;
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai1 = make_ai_with_utt(agent1, seed, &utt).map_err(to_py_err)?;
    let mut ai2 = make_ai_with_utt(agent2, seed, &utt).map_err(to_py_err)?;
    ai1.reset();
    ai2.reset();

    while !gs.gameover() && gs.get_time() < max_cycles {
        if gs.can_execute_any_action(0) {
            let mut action1 = ai1.get_action(0, &gs).map_err(to_py_err)?;
            if !action1.actions.is_empty() {
                gs.issue(&mut action1);
            }
        }
        if gs.can_execute_any_action(1) {
            let mut action2 = ai2.get_action(1, &gs).map_err(to_py_err)?;
            if !action2.actions.is_empty() {
                gs.issue(&mut action2);
            }
        }
        gs.cycle().map_err(to_py_err)?;
    }

    let result = PyDict::new(py);
    result.set_item("agent1", agent1)?;
    result.set_item("agent2", agent2)?;
    result.set_item("winner", gs.winner())?;
    result.set_item("cycles", gs.get_time())?;
    result.set_item("gameover", gs.gameover())?;
    Ok(result.unbind().into())
}

/// Runs a match between two registered agents.
#[pyfunction]
#[pyo3(signature = (agent1, agent2, map_path, max_cycles = 5000, seed = 0, utt_version = 1))]
fn run_match(
    py: Python<'_>,
    agent1: &str,
    agent2: &str,
    map_path: &str,
    max_cycles: i32,
    seed: i64,
    utt_version: i32,
) -> PyResult<PyObject> {
    run_match_impl(agent1, agent2, map_path, max_cycles, seed, utt_version, py)
}

/// Common registry names accepted by the environment opponent and match runner.
#[pyfunction]
fn list_agents() -> Vec<&'static str> {
    vec![
        "PassiveAI",
        "WorkerRush",
        "LightRush",
        "HeavyRush",
        "RangedRush",
        "WorkerDefense",
        "LightDefense",
        "HeavyDefense",
        "RangedDefense",
        "CoacAI",
        "CoacAIFixed",
        "Mayari",
        "MayariFixed",
        "Droplet",
        "DropletFixed",
        "GuidedRojoA3N",
        "GuidedRojoA3NFixed",
        "Izanagi",
        "IzanagiFixed",
        "MixedBot",
        "MixedBotFixed",
        "Tiamat",
        "TiamatFixed",
        "UCT",
        "UCTUnitActions",
        "NaiveMCTS",
        "BS1_NaiveMCTS",
        "BS2_NaiveMCTS",
        "BS3_NaiveMCTS",
        "MLPSMCTS",
        "AHTNAI",
        "PuppetNoPlan",
        "PuppetSearchAB",
        "PuppetSearchMCTS",
    ]
}

/// Module-level version.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGymRtsEnv>()?;
    m.add_class::<PyAgent>()?;
    m.add_function(wrap_pyfunction!(run_match, m)?)?;
    m.add_function(wrap_pyfunction!(list_agents, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
