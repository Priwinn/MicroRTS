//! Puppet-style configurable scripts and search (`ai.puppet`).
//!
//! This is a faithful port of the Java package `src/ai/puppet`:
//!
//! * [`ConfigurableScript`], [`Options`] and choice-combination enumeration
//! * [`SingleChoiceConfigurableScript`]
//! * [`BasicConfigurableScript`]
//! * [`PuppetBase`] (budgets, simulation and plan bookkeeping)
//! * [`PuppetNoPlan`]
//! * [`PuppetSearchAB`] with the full iterative ABCD search
//! * [`PuppetSearchMCTS`] and [`PuppetMCTSNode`]
//! * `CacheTable`, `TranspositionTable` and `PuppetGameState`
//!
//! Unit identity is mapped to the crate's stable unit slots, which is the Rust
//! equivalent of Java's object identity in `HashMap<Unit, ...>` (the
//! abstraction layer already does this).
//!
//! Java quirks are documented where they matter and intentionally reproduced.
//! The main behavioral adaptations are the ones that cannot be expressed in
//! safe Rust (Java null dereferences are documented at the relevant place), the
//! time-seeded hash randomness (replaced by fixed seeds plus a second hash that
//! validates cache hits), and Java's identity-keyed abstract-action map (Rust
//! uses stable slots, so `BasicConfigurableScript` tracks PGS identity to
//! reproduce LinkedHashMap insertion order on cloned states).
//!
//! # Corrected variants
//!
//! The faithful controllers above reproduce the Java bugs. The separate
//! [`PuppetNoPlanFixed`], [`PuppetSearchABFixed`] and [`PuppetSearchMCTSFixed`]
//! controllers opt into the corrections classified as **Bug** in
//! `docs/ai/correctness/JAVA_QUIRK_CORRECTIONS.md`:
//!
//! * [`choice_combinations_by_id`] and [`FixedChoicePointScript`] store a
//!   choice point's enum ordinal (`Options::id`) instead of its position in the
//!   applicable-choice collection. Java's `setChoices` treats the first value
//!   as an enum ordinal, so the faithful pairs select the wrong point whenever
//!   the applicable collection is not in ordinal order.
//! * The fixed search flips `nextPlayerInSimultaneousNode` after the second
//!   move of a simultaneous cycle. The faithful port (like Java) only carries
//!   the value through the first move when the second move comes from the
//!   cache table, so the next cycle starts with the player who just moved.
//! * `clone()` deep-copies the search tree, plan, tables and statistics. Java's
//!   clone copies the plan, frame and timestamp but not the stack/head, so the
//!   clone cannot continue the search and shares mutable plan nodes.
//! * Statistics count searches from zero and return zeroed averages before the
//!   first completed search instead of Java's `allSearches` starting at `-1`
//!   and dividing by zero (or printing `-` after the first search).
//! * The fixed default script uses the crate's cache-free
//!   [`FloodFillPathFinder`]. Java's `FloodFillPathFinding` caches distance
//!   fields per target cell and only invalidates the immediate next cell, so it
//!   can route through cells that became blocked.
//!
//! Quirks that are deliberately preserved in the fixed variants: the Light
//! default before Worker, inconsistent own/free resource definitions,
//! expansion reservations, the stale frame budget field, plan setters that do
//! not recompute `PLAN`, and the previous-best alpha/beta update order.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::{Rc, Weak};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT,
    DIRECTION_UP, TYPE_MOVE,
};
use crate::ai::abstraction::{shared_path_finder, AbstractionLayerAI, SharedPathFinder};
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction, VICTORY};
use crate::ai::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType,
    ParameterValue, AI,
};
use crate::error::{Error, Result};
use crate::pathfinding::{FloodFillPathFinder, PathFinder};
use crate::pgs::PhysicalGameState;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Player, Unit, UnitTypeId, UnitTypeTable};

/// One `(choice point, option)` pair, the equivalent of `util.Pair<Integer,Integer>`.
pub type Choice = (usize, i32);

/// One complete assignment of all choices, as returned by
/// `ConfigurableScript.getChoiceCombinations`.
pub type ChoiceCombination = Vec<Choice>;

/// Java's `ConfigurableScript.Options` inner class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub id: usize,
    pub options: Vec<i32>,
}

impl Options {
    pub fn new(id: usize, options: Vec<i32>) -> Self {
        Self { id, options }
    }

    pub fn num_options(&self) -> usize {
        self.options.len()
    }

    pub fn get_option(&self, o: usize) -> i32 {
        self.options[o]
    }

    /// Java's `Options.clone()` shares the `int[]` with the original. The array
    /// is never mutated, so cloning the `Vec` is observationally equivalent.
    pub fn clone_options(&self) -> Self {
        Self {
            id: self.id,
            options: self.options.clone(),
        }
    }

    /// Java's `toString()` prints `"(" + id + ",[" + options + "])"`, which for
    /// an `int[]` is the JVM identity string (`[I@...`), not the contents. This
    /// method keeps a readable representation instead (only used for debugging).
    pub fn java_like_string(&self) -> String {
        format!("({},[{:?}])", self.id, self.options)
    }
}

/// Enumerates the Cartesian product exactly like
/// `ConfigurableScript.getChoiceCombinations`'s mixed-radix loop.
///
/// Quirk: Java stores the *position in the applicable-options collection* in
/// the pair (`opt`), not `Options.id` (the enum ordinal). Those coincide for
/// `BasicConfigurableScript` (it always returns UNITTYPE then EXPAND) and for
/// `SingleChoiceConfigurableScript`, so the quirk is harmless there but is
/// preserved here. Use [`choice_combinations_by_id`] for the corrected
/// ordinal-based enumeration.
pub fn choice_combinations(options: &[Options]) -> Vec<ChoiceCombination> {
    choice_combinations_impl(options, false)
}

/// Corrected [`choice_combinations`]: the pair's first element is
/// [`Options::id`] (the Java enum ordinal), as `ConfigurableScript.setChoices`
/// expects. The combination *order* is unchanged because it only depends on
/// the mixed-radix position.
pub fn choice_combinations_by_id(options: &[Options]) -> Vec<ChoiceCombination> {
    choice_combinations_impl(options, true)
}

fn choice_combinations_impl(
    options: &[Options],
    use_enum_ordinals: bool,
) -> Vec<ChoiceCombination> {
    let n = options.len();
    let mut reps = vec![1usize; n + 1];
    for (j, rep) in reps.iter_mut().enumerate().take(n) {
        *rep = 1;
        for o in options.iter().skip(j) {
            *rep *= o.num_options();
        }
    }
    reps[n] = 1;

    let mut count = 1usize;
    for o in options {
        count *= o.num_options();
    }

    let mut combinations = vec![Vec::with_capacity(n); count];
    for (opt, o) in options.iter().enumerate() {
        let point = if use_enum_ordinals { o.id } else { opt };
        for choi in 0..o.num_options() {
            for k in 0..reps[opt + 1] {
                let cycles = count / reps[opt];
                for it in 0..cycles {
                    let index = it * reps[opt] + choi * reps[opt + 1] + k;
                    combinations[index].push((point, o.get_option(choi)));
                }
            }
        }
    }
    combinations
}

/// The Java `ConfigurableScript<T>` contract, specialized to the ordinal-indexed
/// choice points used by the two concrete scripts in this package.
pub trait ConfigurableScript {
    fn reset(&mut self);
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction>;

    fn set_choices(&mut self, choices: &[Choice]);
    fn set_default_choices(&mut self);
    /// Current option value per choice point (Java's protected `choices` map).
    fn choices(&self) -> &[i32];
    fn get_choice_combinations(&self, player: i32, gs: &GameState) -> Vec<ChoiceCombination>;
    fn get_applicable_choice_points(&self, player: i32, gs: &GameState) -> Vec<Options>;
    fn get_all_choice_points(&self) -> Vec<Options>;
    fn initialize_choices(&mut self);

    fn clone_script(&self) -> Box<dyn ConfigurableScript>;
    fn name(&self) -> &'static str;
    /// Enum names in ordinal order, used by `Move::to_string`.
    fn choice_point_names(&self) -> Vec<&'static str>;

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}

/// Shared implementation of the two choice maps in the Java class.
fn set_choices_from_pairs(choices: &mut [i32], pairs: &[Choice]) {
    for (point, value) in pairs {
        // Java does `choicePointValues[c.m_a]`, i.e. an array index that throws
        // when out of range. Direct indexing preserves that contract.
        choices[*point] = *value;
    }
}

fn set_defaults_from_points(choices: &mut [i32], choice_points: &[Options]) {
    for (i, point) in choice_points.iter().enumerate() {
        if let Some(value) = point.options.first() {
            choices[i] = *value;
        }
    }
}

/// Player to use for the node created after both sides of a simultaneous cycle
/// have moved. The faithful Java port keeps the current value (the player who
/// just moved); the corrected variants advance to the other player.
#[inline]
fn next_after_second_move(fixed: bool, next_player: i32) -> i32 {
    if fixed {
        1 - next_player
    } else {
        next_player
    }
}

// ---------------------------------------------------------------------------
// SingleChoiceConfigurableScript
// ---------------------------------------------------------------------------

/// Java's `enum SingleChoice { SINGLE }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingleChoice {
    Single,
}

impl SingleChoice {
    pub const fn name(self) -> &'static str {
        "SINGLE"
    }
}

/// Java's `SingleChoiceConfigurableScript`.
pub struct SingleChoiceConfigurableScript {
    scripts: Vec<Box<dyn AI>>,
    choice_points: Vec<Options>,
    choices: Vec<i32>,
    pf: SharedPathFinder,
}

impl SingleChoiceConfigurableScript {
    pub fn new(scripts: Vec<Box<dyn AI>>) -> Self {
        Self::with_path_finder(scripts, shared_path_finder(FloodFillPathFinder::default()))
    }

    pub fn with_path_finder(scripts: Vec<Box<dyn AI>>, pf: SharedPathFinder) -> Self {
        let mut script = Self {
            scripts,
            choice_points: Vec::new(),
            choices: vec![0],
            pf,
        };
        script.reset();
        script
    }
}

impl ConfigurableScript for SingleChoiceConfigurableScript {
    fn reset(&mut self) {
        // ConfigurableScript.reset only initializes choices; AbstractionLayerAI's
        // `actions` map is deliberately *not* cleared (Java does not call super).
        self.initialize_choices();
        self.set_default_choices();
        for script in &mut self.scripts {
            script.reset();
        }
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let index = self.choices[SingleChoice::Single as usize] as usize;
        self.scripts.get_mut(index).map_or_else(
            || {
                Err(Error::Invalid(format!(
                    "puppet single choice {index} out of range"
                )))
            },
            |script| script.get_action(player, gs),
        )
    }

    fn set_choices(&mut self, choices: &[Choice]) {
        set_choices_from_pairs(&mut self.choices, choices);
    }

    fn set_default_choices(&mut self) {
        set_defaults_from_points(&mut self.choices, &self.choice_points);
    }

    fn choices(&self) -> &[i32] {
        &self.choices
    }

    fn get_choice_combinations(&self, player: i32, gs: &GameState) -> Vec<ChoiceCombination> {
        choice_combinations(&self.get_applicable_choice_points(player, gs))
    }

    fn get_applicable_choice_points(&self, _player: i32, _gs: &GameState) -> Vec<Options> {
        self.get_all_choice_points()
    }

    fn get_all_choice_points(&self) -> Vec<Options> {
        self.choice_points.clone()
    }

    fn initialize_choices(&mut self) {
        let options: Vec<i32> = (0..self.scripts.len() as i32).collect();
        self.choice_points = vec![Options::new(SingleChoice::Single as usize, options)];
    }

    fn clone_script(&self) -> Box<dyn ConfigurableScript> {
        let mut scripts: Vec<Box<dyn AI>> = self
            .scripts
            .iter()
            .map(|script| script.clone_box())
            .collect();
        // Java's constructor calls reset(), which resets every cloned script.
        for script in &mut scripts {
            script.reset();
        }
        // Java passes the same PathFinding object to the clone.
        Box::new(Self {
            scripts,
            choice_points: self.choice_points.clone(),
            choices: self.choices.clone(),
            pf: Rc::clone(&self.pf),
        })
    }

    fn name(&self) -> &'static str {
        "SingleChoiceConfigurableScript"
    }

    fn choice_point_names(&self) -> Vec<&'static str> {
        vec![SingleChoice::Single.name()]
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::Custom("PathFinding"),
                ParameterValue::String("FloodFillPathFinding".to_string()),
            ),
            ParameterSpecification::new(
                "Scripts",
                ParameterType::Custom("AI[]"),
                ParameterValue::String(format!("{} scripts", self.scripts.len())),
            ),
        ]
    }
}

impl fmt::Display for SingleChoiceConfigurableScript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scripts: Vec<&str> = self.scripts.iter().map(|script| script.name()).collect();
        write!(f, "SingleChoicePoint({},)", scripts.join(","))
    }
}

// ---------------------------------------------------------------------------
// BasicConfigurableScript
// ---------------------------------------------------------------------------

/// Java's `enum BasicChoicePoint { UNITTYPE, EXPAND }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasicChoicePoint {
    UnitType,
    Expand,
}

impl BasicChoicePoint {
    pub const fn ordinal(self) -> usize {
        match self {
            BasicChoicePoint::UnitType => 0,
            BasicChoicePoint::Expand => 1,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            BasicChoicePoint::UnitType => "UNITTYPE",
            BasicChoicePoint::Expand => "EXPAND",
        }
    }
}

const BASE_RESOURCE_RADIUS: i32 = 8;

/// Faithful port of Java's `FloodFillPathFinding`, including its per-target
/// distance cache and early BFS break at the start cell. The crate's shared
/// `FloodFillPathFinder` intentionally runs a fresh full BFS per query; that
/// simplification changes `BasicConfigurableScript` actions on larger melee
/// maps because Java can return an action from stale cached distances.
struct PuppetFloodFillPathFinder {
    /// Java caches the `int[][]` by reference and never mutates a cached entry
    /// (a miss allocates a fresh array). `Rc` reproduces that sharing, so a
    /// cache hit does not copy the whole distance array; the old port cloned it
    /// on every hit and again on every store.
    cache: HashMap<usize, Rc<Vec<i32>>>,
    free: Vec<bool>,
    /// Reused BFS queue. Java allocates an `ArrayList` sized `h * w` per fill;
    /// the queue contents are identical (same push/pop order).
    fringe: Vec<(i32, i32)>,
    /// Reused flat copy of `GameState.getAllFree()` for the current fill.
    gs_free: Vec<bool>,
    w: usize,
    h: usize,
    last_frame: i32,
}

impl Default for PuppetFloodFillPathFinder {
    fn default() -> Self {
        Self {
            cache: HashMap::new(),
            free: Vec::new(),
            fringe: Vec::new(),
            gs_free: Vec::new(),
            w: 0,
            h: 0,
            last_frame: -1,
        }
    }
}

impl PuppetFloodFillPathFinder {
    fn bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h
    }

    #[inline]
    fn distance_in(w: usize, h: usize, distances: &[i32], x: i32, y: i32) -> i32 {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            distances[x as usize + y as usize * w]
        } else {
            i32::MAX
        }
    }

    fn init_free(&mut self, resource_usage: Option<&ResourceUsage>) {
        let size = self.w * self.h;
        self.free.clear();
        self.free.resize(size, true);
        if let Some(ru) = resource_usage {
            for position in &ru.positions_used {
                if *position < self.free.len() {
                    self.free[*position] = false;
                }
            }
        }
    }

    fn do_flood_fill(
        &mut self,
        start_x: i32,
        start_y: i32,
        final_x: i32,
        final_y: i32,
        distances: &mut [i32],
    ) {
        self.fringe.clear();
        self.fringe.push((start_x, start_y));
        let mut reached = false;
        let mut index = 0;
        while index < self.fringe.len() {
            let (x, y) = self.fringe[index];
            for (next_x, next_y) in [(x - 1, y), (x, y - 1), (x + 1, y), (x, y + 1)] {
                if next_x == final_x && next_y == final_y {
                    reached = true;
                }
                if self.bounds(next_x, next_y) {
                    let pos = next_x as usize + next_y as usize * self.w;
                    if distances[pos] == i32::MAX && self.free[pos] && self.gs_free[pos] {
                        distances[pos] = distances[x as usize + y as usize * self.w] + 1;
                        self.fringe.push((next_x, next_y));
                    }
                }
            }
            if reached {
                break;
            }
            index += 1;
        }
    }

    fn cached_action_in(w: usize, h: usize, distances: &[i32], start: &Unit) -> Option<UnitAction> {
        let x = start.x;
        let y = start.y;
        let dists = [
            Self::distance_in(w, h, distances, x - 1, y),
            Self::distance_in(w, h, distances, x, y - 1),
            Self::distance_in(w, h, distances, x + 1, y),
            Self::distance_in(w, h, distances, x, y + 1),
        ];
        let directions = [
            DIRECTION_LEFT,
            DIRECTION_UP,
            DIRECTION_RIGHT,
            DIRECTION_DOWN,
        ];
        let mut index = 0;
        let mut min = dists[0];
        for (i, distance) in dists.iter().enumerate().skip(1) {
            if *distance < min {
                index = i;
                min = *distance;
            }
        }
        if min == i32::MAX {
            None
        } else {
            Some(UnitAction::with_parameter(TYPE_MOVE, directions[index]))
        }
    }

    fn calculate_distances(
        &mut self,
        start: &Unit,
        target_position: usize,
        gs: &GameState,
    ) -> Option<UnitAction> {
        let target_x = (target_position % self.w) as i32;
        let target_y = (target_position / self.w) as i32;
        let size = self.w * self.h;
        let mut distances = vec![i32::MAX; size];
        distances[target_position] = 0;
        if self.gs_free.len() != size {
            self.gs_free.resize(size, true);
        }
        // The buffer has exactly `w * h` cells, so `fill_all_free` cannot fail.
        let _ = gs.fill_all_free(&mut self.gs_free);
        self.do_flood_fill(target_x, target_y, start.x, start.y, &mut distances);
        let action = Self::cached_action_in(self.w, self.h, &distances, start);
        self.cache.insert(target_position, Rc::new(distances));
        action
    }
}

impl PathFinder for PuppetFloodFillPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        start: &Unit,
        target_position: usize,
        range: i32,
        gs: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let width = gs.pgs().width() as usize;
        let height = gs.pgs().height() as usize;
        if self.w != width || self.h != height {
            self.w = width;
            self.h = height;
            self.cache.clear();
        }
        if target_position >= self.w * self.h {
            return None;
        }
        let target_x = (target_position % self.w) as i32;
        let target_y = (target_position / self.w) as i32;
        let dx = start.x - target_x;
        let dy = start.y - target_y;
        if dx * dx + dy * dy <= range * range {
            return None;
        }
        if gs.get_time() < self.last_frame {
            self.cache.clear();
        }
        self.last_frame = gs.get_time();
        self.init_free(resource_usage);

        if let Some(distances) = self.cache.get(&target_position) {
            let cached = Self::cached_action_in(self.w, self.h, distances.as_slice(), start);
            if let Some(action) = cached {
                // The cached action is always a TYPE_MOVE, whose resource usage
                // is exactly its single target cell. Compute it directly instead
                // of building an allocated `ResourceUsage` (Java's `r_cache`
                // makes the generic call free; Rust recomputes and allocates).
                let mut pos = start.x + start.y * gs.pgs().width();
                match action.parameter {
                    DIRECTION_UP => pos -= gs.pgs().width(),
                    DIRECTION_RIGHT => pos += 1,
                    DIRECTION_DOWN => pos += gs.pgs().width(),
                    DIRECTION_LEFT => pos -= 1,
                    _ => {}
                }
                let pos = pos.max(0) as usize;
                let x = (pos % self.w) as i32;
                let y = (pos / self.w) as i32;
                if self.free[pos] && gs.free(x, y) {
                    return Some(action);
                }
                self.cache.remove(&target_position);
            } else {
                self.cache.remove(&target_position);
            }
        }
        self.calculate_distances(start, target_position, gs)
    }
}

/// Java's `BasicConfigurableScript`.
///
/// Java also declares `Random r = new Random()` but never uses it; omitted.
/// Java compares `UnitType` objects by reference; this port compares cached
/// `UnitTypeId` indices (equivalent when the script and game share a table, as
/// they do through the controller constructors).
pub struct BasicConfigurableScript {
    layer: AbstractionLayerAI,
    /// Java's `BasicConfigurableScript` stores the `UnitTypeTable` reference and
    /// its `clone()` passes the same object to the copy. `Arc` models that, so a
    /// script clone no longer deep-copies every `UnitType` (name strings and
    /// capability vectors) and re-runs the seven name lookups.
    utt: Arc<UnitTypeTable>,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    light_type: UnitTypeId,
    heavy_type: UnitTypeId,
    ranged_type: UnitTypeId,
    resource_type: UnitTypeId,

    resources_used: i32,
    nbases: i32,
    nbarracks: i32,
    /// Java declares/counts these but never reads them. Kept for parity.
    #[allow(dead_code)]
    nresources: i32,
    ownresources: i32,
    abandonedbases: i32,
    freeresources: i32,
    /// Java declares/counts this but never reads it. Kept for parity.
    #[allow(dead_code)]
    nworkers: i32,

    choice_points: Vec<Options>,
    choices: Vec<i32>,
    /// Java keys abstract actions by `Unit` object identity. When `getAction`
    /// is called on a different/cloned `GameState`, every old key is dead and
    /// `translateActions` removes it, so the surviving action order is the order
    /// used in the current call. Rust keys by stable slot, which would otherwise
    /// re-use the old slot position (and let a stale action suppress a build).
    /// Track the PGS allocation address to mimic Java's identity semantics.
    /// A raw address (not `Rc`/`Weak`) is used so it does not participate in
    /// `Arc::make_mut`'s copy-on-write reference counting.
    last_action_pgs: Option<usize>,
}

impl BasicConfigurableScript {
    pub fn new(utt: &UnitTypeTable) -> Self {
        // Java's BasicConfigurableScript default is FloodFillPathFinding, whose
        // distance cache is behaviorally significant. Use the faithful local
        // port rather than the crate's simplified shared implementation.
        Self::with_path_finder(utt, Box::new(PuppetFloodFillPathFinder::default()))
    }

    pub fn with_path_finder(utt: &UnitTypeTable, pf: Box<dyn PathFinder>) -> Self {
        Self::build(utt, AbstractionLayerAI::from_boxed(pf))
    }

    fn build(utt: &UnitTypeTable, layer: AbstractionLayerAI) -> Self {
        let utt = Arc::new(utt.clone());
        let mut script = Self {
            layer,
            worker_type: utt.index_of_name("Worker").unwrap_or(0),
            base_type: utt.index_of_name("Base").unwrap_or(0),
            barracks_type: utt.index_of_name("Barracks").unwrap_or(0),
            light_type: utt.index_of_name("Light").unwrap_or(0),
            heavy_type: utt.index_of_name("Heavy").unwrap_or(0),
            ranged_type: utt.index_of_name("Ranged").unwrap_or(0),
            resource_type: utt.index_of_name("Resource").unwrap_or(0),
            utt,
            resources_used: 0,
            nbases: 0,
            nbarracks: 0,
            nresources: 0,
            ownresources: 0,
            abandonedbases: 0,
            freeresources: 0,
            nworkers: 0,
            choice_points: Vec::new(),
            choices: vec![0; 2],
            last_action_pgs: None,
        };
        script.reset();
        script
    }

    /// Cheap `clone()`: share the unit type table and path finder, start with an
    /// empty abstract-action map and the Java constructor's zeroed counters, then
    /// copy the two choice structures. Equivalent to Java's
    /// `new BasicConfigurableScript(utt, pf)` + `choices`/`choicePoints` copy.
    fn clone_shell(&self) -> Self {
        Self {
            layer: AbstractionLayerAI::with_shared_path_finder(Rc::clone(&self.layer.pf)),
            utt: Arc::clone(&self.utt),
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            light_type: self.light_type,
            heavy_type: self.heavy_type,
            ranged_type: self.ranged_type,
            resource_type: self.resource_type,
            resources_used: 0,
            nbases: 0,
            nbarracks: 0,
            nresources: 0,
            ownresources: 0,
            abandonedbases: 0,
            freeresources: 0,
            nworkers: 0,
            choice_points: self.choice_points.clone(),
            choices: self.choices.clone(),
            last_action_pgs: None,
        }
    }

    pub fn choices(&self) -> &[i32] {
        &self.choices
    }

    pub fn man_dist(&self, u1: &Unit, u2: &Unit) -> i32 {
        (u2.x - u1.x).abs() + (u2.y - u1.y).abs()
    }

    pub fn sq_dist(&self, u1: &Unit, u2: &Unit) -> i32 {
        let x_diff = (u1.x - u2.x).abs();
        let y_diff = (u1.y - u2.y).abs();
        x_diff * x_diff + y_diff * y_diff
    }

    /// Reference-returning form of [`Self::find_closest_by_predicate`], used by
    /// the hot action-generation paths. Java holds live `Unit` references; the
    /// fields inspected here do not change during a call, so avoiding the clone
    /// is observationally equivalent and removes one allocation per improvement.
    fn find_closest_ref<'a, F>(
        &self,
        from: &Unit,
        predicate: F,
        pgs: &'a PhysicalGameState,
    ) -> Option<&'a Unit>
    where
        F: Fn(&Unit) -> bool,
    {
        let mut closest_unit: Option<&Unit> = None;
        let mut closest_distance = 0;
        for u2 in &pgs.units {
            if predicate(u2) {
                let d = (u2.x - from.x).abs() + (u2.y - from.y).abs();
                if closest_unit.is_none() || d < closest_distance {
                    closest_unit = Some(u2);
                    closest_distance = d;
                }
            }
        }
        closest_unit
    }

    pub fn find_closest_by_predicate<F>(
        &self,
        from: &Unit,
        predicate: F,
        pgs: &PhysicalGameState,
    ) -> Option<Unit>
    where
        F: Fn(&Unit) -> bool,
    {
        self.find_closest_ref(from, predicate, pgs).cloned()
    }

    pub fn find_closest_by_type(
        &self,
        from: &Unit,
        target_type: UnitTypeId,
        pgs: &PhysicalGameState,
    ) -> Option<Unit> {
        self.find_closest_by_predicate(from, |u| u.type_id == target_type, pgs)
    }

    /// Java calls `findClosest(from, type, findClosest(...), pgs)` without a
    /// null check, so a missing first unit throws NPE. Rust returns `None`.
    pub fn find_second_closest_by_type(
        &self,
        from: &Unit,
        target_type: UnitTypeId,
        pgs: &PhysicalGameState,
    ) -> Option<Unit> {
        let first = self.find_closest_by_type(from, target_type, pgs)?;
        self.find_closest_by_type_except(from, target_type, &first, pgs)
    }

    pub fn find_closest_by_type_except(
        &self,
        from: &Unit,
        target_type: UnitTypeId,
        except: &Unit,
        pgs: &PhysicalGameState,
    ) -> Option<Unit> {
        self.find_closest_by_predicate(from, |u| u.type_id == target_type && u.id != except.id, pgs)
    }

    pub fn find_closest_by_type_and_player(
        &self,
        from: &Unit,
        target_type: UnitTypeId,
        target_player: i32,
        pgs: &PhysicalGameState,
    ) -> Option<Unit> {
        self.find_closest_by_predicate(
            from,
            |u| u.type_id == target_type && u.player == target_player,
            pgs,
        )
    }

    pub fn find_closest_by_player(
        &self,
        from: &Unit,
        target_player: i32,
        pgs: &PhysicalGameState,
    ) -> Option<Unit> {
        self.find_closest_by_predicate(from, |u| u.player == target_player, pgs)
    }

    fn unit_type(&self, id: UnitTypeId) -> &crate::units::UnitType {
        &self.utt.unit_types[id]
    }

    fn base_behavior(&mut self, u: &Unit, resources: i32) {
        let worker_cost = self.unit_type(self.worker_type).cost;
        if self.choices[BasicChoicePoint::UnitType.ordinal()] == self.worker_type as i32
            && resources >= worker_cost + self.resources_used
        {
            self.layer.train(u, self.worker_type);
            self.resources_used += worker_cost;
        }
    }

    fn barracks_behavior(&mut self, u: &Unit, resources: i32) {
        let Some(to_build) = self
            .utt
            .get_unit_type(self.choices[BasicChoicePoint::UnitType.ordinal()] as usize)
        else {
            // Java would throw NPE on `toBuild.canHarvest`.
            return;
        };
        if !to_build.can_harvest {
            let cost = to_build.cost;
            if resources >= cost + self.resources_used {
                self.layer.train(u, to_build.id as UnitTypeId);
                self.resources_used += cost;
            }
        }
    }

    fn melee_unit_behavior(&mut self, u: &Unit, player: i32, gs: &GameState) {
        let pgs = gs.pgs();
        let mut closest_enemy: Option<&Unit> = None;
        let mut closest_distance = 0;
        for u2 in &pgs.units {
            if u2.player >= 0 && u2.player != player {
                let d = self.man_dist(u, u2);
                if closest_enemy.is_none() || d < closest_distance {
                    closest_enemy = Some(u2);
                    closest_distance = d;
                }
            }
        }
        let Some(enemy) = closest_enemy else {
            return;
        };

        let enemy_range = gs.utt().unit_types[enemy.type_id].attack_range;
        let own_range = gs.utt().unit_types[u.type_id].attack_range;
        if enemy_range < own_range && self.sq_dist(u, enemy) <= enemy_range * enemy_range {
            let x_diff = u.x - enemy.x; // > 0: enemy is left
            let y_diff = u.y - enemy.y; // > 0: enemy is up
            let mut target_x = u.x;
            let mut target_y = u.y;
            if x_diff.abs() > y_diff.abs() {
                if x_diff > 0 && target_x < pgs.width() - 1 {
                    target_x = u.x + 1;
                } else if x_diff < 0 && target_x > 0 {
                    target_x = u.x - 1;
                }
            } else if y_diff > 0 && target_y < pgs.height() - 1 {
                target_y = u.y + 1;
            } else if y_diff < 0 && target_y > 0 {
                target_y = u.y - 1;
            }
            if gs.free(target_x, target_y) {
                self.layer.move_to(u, target_x, target_y);
            } else {
                self.layer.attack(u, enemy.slot);
            }
        } else {
            self.layer.attack(u, enemy.slot);
        }
    }

    fn workers_behavior(&mut self, workers: &[&Unit], p: &Player, gs: &GameState) {
        let pgs = gs.pgs();
        if workers.is_empty() {
            return;
        }

        let bases: Vec<&Unit> = pgs
            .units
            .iter()
            .filter(|u| u.type_id == self.base_type && u.player == p.id)
            .collect();

        let mut free_workers: Vec<&Unit> = workers.to_vec();
        let mut reserved_positions: Vec<usize> = Vec::new();
        let base_cost = self.unit_type(self.base_type).cost;
        let barracks_cost = self.unit_type(self.barracks_type).cost;

        if self.nbases == 0
            && !free_workers.is_empty()
            && p.resources >= base_cost + self.resources_used
        {
            let u = free_workers.remove(0);
            self.layer.build_if_not_already_building(
                u,
                self.base_type,
                u.x,
                u.y,
                &mut reserved_positions,
                pgs,
            );
            // Java increments even if findBuildingPosition returned -1 or the
            // worker was already building the same type.
            self.resources_used += base_cost;
        }

        let chosen_type = self.choices[BasicChoicePoint::UnitType.ordinal()] as usize;
        let chosen_can_harvest = self
            .utt
            .get_unit_type(chosen_type)
            .is_some_and(|t| t.can_harvest);
        if self.nbarracks < (self.nbases - self.abandonedbases)
            && !chosen_can_harvest
            && p.resources >= barracks_cost + self.resources_used
            && !free_workers.is_empty()
        {
            let u = free_workers.remove(0);
            if let Some(base) = bases.get(self.nbarracks as usize) {
                self.layer.build_if_not_already_building(
                    u,
                    self.barracks_type,
                    base.x,
                    base.y,
                    &mut reserved_positions,
                    pgs,
                );
                self.resources_used += barracks_cost;
            } else {
                // Java would throw IndexOutOfBoundsException here.
            }
        }

        // expand
        if self.choices[BasicChoicePoint::Expand.ordinal()] > 0
            && self.nbarracks >= 1
            && (self.nbases - self.abandonedbases) <= 1
            && self.freeresources > 0
            && !free_workers.is_empty()
        {
            if p.resources >= base_cost + self.resources_used {
                let u = free_workers.remove(0);
                let resource_type = self.resource_type;
                let base_type = self.base_type;
                let enemy = 1 - p.id;
                // Java uses radius 10 here, not BASE_RESOURCE_RADIUS (8).
                let closest_free_resource = self.find_closest_ref(
                    u,
                    |unit| {
                        unit.type_id == resource_type
                            && pgs
                                .get_units_around(unit.x, unit.y, 10)
                                .iter()
                                .all(|a| a.player != enemy && a.type_id != base_type)
                    },
                    pgs,
                );
                if let Some(resource) = closest_free_resource {
                    self.layer.build_if_not_already_building(
                        u,
                        self.base_type,
                        resource.x,
                        resource.y,
                        &mut reserved_positions,
                        pgs,
                    );
                }
                // Java reserves the base cost even when no free resource exists.
                self.resources_used += base_cost;
            } else {
                // Reserve the cost for the next call, as Java does.
                self.resources_used += base_cost;
            }
        }

        while self.choices[BasicChoicePoint::UnitType.ordinal()] == self.worker_type as i32
            && free_workers.len() > 1
        {
            let u = free_workers.remove(0);
            self.melee_unit_behavior(u, p.id, gs);
        }

        // harvest with all the remaining free workers:
        for &u in &free_workers {
            let mut closest_base: Option<&Unit> = None;
            let mut closest_resource: Option<&Unit> = None;
            let mut closest_distance = 0;
            for u2 in &pgs.units {
                if self.unit_type(u2.type_id).is_resource {
                    let d = self.man_dist(u, u2);
                    if closest_resource.is_none() || d < closest_distance {
                        closest_resource = Some(u2);
                        closest_distance = d;
                    }
                }
            }
            closest_distance = 0;
            for u2 in &pgs.units {
                if self.unit_type(u2.type_id).is_stockpile && u2.player == p.id {
                    let d = self.man_dist(u, u2);
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2);
                        closest_distance = d;
                    }
                }
            }
            if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                self.layer.harvest(u, Some(resource.slot), Some(base.slot));
            }
        }
    }

    /// Java's `getUnitsAround(...).stream().any(...)` without the intermediate
    /// `Vec`. The radius test matches `getUnitsAroundRect`: both axes inclusive.
    #[inline]
    fn any_unit_around(
        pgs: &PhysicalGameState,
        x: i32,
        y: i32,
        range: i32,
        mut predicate: impl FnMut(&Unit) -> bool,
    ) -> bool {
        pgs.units
            .iter()
            .any(|a| (a.x - x).abs() <= range && (a.y - y).abs() <= range && predicate(a))
    }

    fn count_units(&mut self, player: i32, gs: &GameState) -> ResourceUsage {
        let pgs = gs.pgs();
        // The same `ResourceUsage` is needed by `translate_actions` at the end of
        // `get_action`. The game state is immutable for the whole call, so it is
        // computed once here and reused instead of scanning every unit twice.
        let base_usage = gs.get_resource_usage();
        self.resources_used = base_usage.get_resources_used(player as usize);
        self.nworkers = 0;
        self.nbases = 0;
        self.nbarracks = 0;
        self.nresources = 0;
        self.ownresources = 0;
        self.abandonedbases = 0;
        self.freeresources = 0;

        for u2 in &pgs.units {
            if u2.type_id == self.worker_type && u2.player == player {
                self.nworkers += 1;
            }
        }

        let enemy = 1 - player;
        let resource_type = self.resource_type;
        let base_type = self.base_type;
        let barracks_type = self.barracks_type;
        for u2 in &pgs.units {
            if u2.type_id == base_type && u2.player == player {
                self.nbases += 1;
                let has_resource =
                    Self::any_unit_around(pgs, u2.x, u2.y, BASE_RESOURCE_RADIUS, |a| {
                        a.type_id == resource_type
                    });
                if !has_resource {
                    self.abandonedbases += 1;
                }
            }
            if u2.type_id == barracks_type && u2.player == player {
                self.nbarracks += 1;
            }
            if u2.type_id == resource_type {
                self.nresources += 1;
                if Self::any_unit_around(pgs, u2.x, u2.y, BASE_RESOURCE_RADIUS, |a| {
                    a.player == player && a.type_id == base_type
                }) {
                    self.ownresources += 1;
                }
                // Java's `reduce((a,b)->a&&b).get()` is `all`, negated.
                if Self::any_unit_around(pgs, u2.x, u2.y, BASE_RESOURCE_RADIUS, |a| {
                    a.player == enemy || a.type_id == base_type
                }) {
                    self.freeresources += 1;
                }
            }
        }
        base_usage
    }
}

/// Puppet-local equivalent of `AbstractionLayerAI::translate_actions` that reuses
/// the `ResourceUsage` already computed by [`BasicConfigurableScript::count_units`]
/// and keeps each desire's resource usage instead of recomputing it. The state,
/// unit types and cloned units are immutable while `get_action` runs, so both
/// inputs are the same values the shared implementation would recompute; the
/// resulting `PlayerAction` (order included) is identical. Java's `UnitAction`
/// caches `ResourceUsage` (`r_cache`), which is why this recomputation only
/// costs the Rust port.
fn translate_actions_with_base(
    layer: &mut AbstractionLayerAI,
    player: i32,
    gs: &GameState,
    base_usage: ResourceUsage,
) -> PlayerAction {
    let pgs = gs.pgs();
    let mut desires: Vec<(Unit, UnitAction, ResourceUsage)> = Vec::new();
    let mut usage = ResourceUsage::default();
    let mut index = 0;
    while index < layer.actions.len() {
        let slot = layer.actions[index].0;
        let Some(unit) = pgs.get_unit_by_slot(slot).cloned() else {
            layer.actions.remove(index);
            continue;
        };
        if layer.actions[index].1.completed(gs) {
            layer.actions.remove(index);
            continue;
        }
        if gs.get_action_assignment(&unit).is_none() {
            if let Some(action) = layer.actions[index].1.execute(gs, &mut usage) {
                let resource_usage = action.resource_usage(&unit, pgs, gs.utt());
                usage.merge(&resource_usage);
                desires.push((unit, action, resource_usage));
            }
        }
        index += 1;
    }

    let mut player_action = PlayerAction::new();
    player_action.set_resource_usage(base_usage);
    for (unit, action, resource_usage) in desires {
        if player_action.consistent_with(&resource_usage, pgs) {
            player_action.add_unit_action(unit, action);
            player_action.r.merge(&resource_usage);
        }
    }
    // `PlayerAction::fill_with_nones` iterates a clone of `pgs.units`; iterate
    // the live list instead. Same order, same slot checks, same NONE action.
    for unit in &pgs.units {
        if unit.player == player && gs.get_action_assignment(unit).is_none() {
            let found = player_action
                .actions
                .iter()
                .any(|(existing, _)| existing.slot == unit.slot);
            if !found {
                player_action.add_unit_action(unit.clone(), UnitAction::none(10));
            }
        }
    }
    player_action
}

impl ConfigurableScript for BasicConfigurableScript {
    fn reset(&mut self) {
        // Java's ConfigurableScript.reset does not clear the abstraction-layer
        // actions map; only the choices are reinitialized. This is a quirk and is
        // reproduced (all other AIs call AbstractionLayerAI.reset explicitly).
        self.initialize_choices();
        self.set_default_choices();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let pgs = gs.pgs();
        let p = gs
            .get_player(player)
            .ok_or_else(|| Error::Invalid(format!("puppet script: unknown player {player}")))?;

        // Java's action map is keyed by Unit object identity. A cloned/new
        // GameState has new Unit objects, so all old entries are dead and will
        // be removed during translation. Clearing here preserves the surviving
        // order (and avoids acting on stale actions for a different state).
        let pgs_pointer = Arc::as_ptr(&gs.pgs_arc()) as usize;
        if self.last_action_pgs != Some(pgs_pointer) {
            self.layer.reset();
        }
        self.last_action_pgs = Some(pgs_pointer);

        let base_usage = self.count_units(player, gs);

        // Java iterates the live `pgs.getUnits()` list. The fields read here do
        // not change during the call, so borrowing the units avoids the old
        // 36-unit `Vec<Unit>` copy on every decision.
        // behavior of bases:
        for u in &pgs.units {
            if u.type_id == self.base_type
                && u.player == player
                && gs.get_action_assignment(u).is_none()
            {
                self.base_behavior(u, p.resources);
            }
        }

        // behavior of melee units:
        for u in &pgs.units {
            let can_attack = self.unit_type(u.type_id).can_attack;
            let can_harvest = self.unit_type(u.type_id).can_harvest;
            if can_attack
                && !can_harvest
                && u.player == player
                && gs.get_action_assignment(u).is_none()
            {
                self.melee_unit_behavior(u, player, gs);
            }
        }

        // behavior of workers:
        let workers: Vec<&Unit> = pgs
            .units
            .iter()
            .filter(|u| self.unit_type(u.type_id).can_harvest && u.player == player)
            .collect();
        self.workers_behavior(&workers, p, gs);

        // behavior of barracks:
        for u in &pgs.units {
            if u.type_id == self.barracks_type
                && u.player == player
                && gs.get_action_assignment(u).is_none()
            {
                self.barracks_behavior(u, p.resources);
            }
        }

        let pa = translate_actions_with_base(&mut self.layer, player, gs, base_usage);
        Ok(pa)
    }

    fn set_choices(&mut self, choices: &[Choice]) {
        set_choices_from_pairs(&mut self.choices, choices);
    }

    fn set_default_choices(&mut self) {
        set_defaults_from_points(&mut self.choices, &self.choice_points);
    }

    fn choices(&self) -> &[i32] {
        &self.choices
    }

    fn get_choice_combinations(&self, player: i32, gs: &GameState) -> Vec<ChoiceCombination> {
        choice_combinations(&self.get_applicable_choice_points(player, gs))
    }

    fn get_applicable_choice_points(&self, player: i32, gs: &GameState) -> Vec<Options> {
        // This is deliberately a separate counting pass from `count_units`:
        // Java's getApplicableChoicePoints uses slightly different definitions
        // for own/free resources (see the comments below). The neighbour tests
        // are the same inclusive square as `getUnitsAround`, but without the
        // per-base/per-resource vector allocations.
        let pgs = gs.pgs();
        let mut nbarracks = 0;
        let mut nbases = 0;
        let mut abandonedbases = 0;
        let mut ownresources = 0;
        let mut freeresources = 0;
        let resource_type = self.resource_type;
        let base_type = self.base_type;
        let barracks_type = self.barracks_type;

        for u2 in &pgs.units {
            if u2.player == player {
                if u2.type_id == barracks_type {
                    nbarracks += 1;
                }
                if u2.type_id == base_type {
                    nbases += 1;
                    let has_resource =
                        Self::any_unit_around(pgs, u2.x, u2.y, BASE_RESOURCE_RADIUS, |a| {
                            a.type_id == resource_type
                        });
                    if !has_resource {
                        abandonedbases += 1;
                    }
                }
            }
            if u2.type_id == resource_type {
                let own = Self::any_unit_around(pgs, u2.x, u2.y, BASE_RESOURCE_RADIUS, |a| {
                    a.player == player && a.type_id == base_type
                });
                if own {
                    ownresources += 1;
                }
                // Unlike getAction, this only looks for *any* base (the player
                // check is commented out in Java), and ignores enemies.
                let has_base = Self::any_unit_around(pgs, u2.x, u2.y, BASE_RESOURCE_RADIUS, |a| {
                    a.type_id == base_type
                });
                if !has_base {
                    freeresources += 1;
                }
            }
        }

        let mut choices = Vec::with_capacity(2);
        if nbarracks > 0 {
            choices.push(Options::new(
                BasicChoicePoint::UnitType.ordinal(),
                vec![
                    self.light_type as i32,
                    self.ranged_type as i32,
                    self.heavy_type as i32,
                ],
            ));
        } else {
            choices.push(Options::new(
                BasicChoicePoint::UnitType.ordinal(),
                vec![
                    self.worker_type as i32,
                    self.light_type as i32,
                    self.ranged_type as i32,
                    self.heavy_type as i32,
                ],
            ));
        }

        if nbarracks < 1 || (nbases - abandonedbases) > 1 || freeresources == 0 {
            choices.push(Options::new(BasicChoicePoint::Expand.ordinal(), vec![0]));
        } else if ownresources == 0 {
            choices.push(Options::new(BasicChoicePoint::Expand.ordinal(), vec![1]));
        } else {
            choices.push(Options::new(BasicChoicePoint::Expand.ordinal(), vec![0, 1]));
        }
        choices
    }

    fn get_all_choice_points(&self) -> Vec<Options> {
        self.choice_points.clone()
    }

    fn initialize_choices(&mut self) {
        self.choice_points = vec![
            Options::new(
                BasicChoicePoint::UnitType.ordinal(),
                // Quirk: the default first option is Light, while
                // getApplicableChoicePoints lists Worker first when there is no
                // barracks. Preserved because `setDefaultChoices` is called
                // before a plan without choices is applied.
                vec![
                    self.light_type as i32,
                    self.worker_type as i32,
                    self.ranged_type as i32,
                    self.heavy_type as i32,
                ],
            ),
            Options::new(BasicChoicePoint::Expand.ordinal(), vec![0, 1]),
        ];
    }

    fn clone_script(&self) -> Box<dyn ConfigurableScript> {
        // Java passes the same PathFinding and UnitTypeTable objects and starts
        // with an empty abstraction-layer action map, then copies the choices.
        Box::new(self.clone_shell())
    }

    fn name(&self) -> &'static str {
        "BasicConfigurableScript"
    }

    fn choice_point_names(&self) -> Vec<&'static str> {
        vec![
            BasicChoicePoint::UnitType.name(),
            BasicChoicePoint::Expand.name(),
        ]
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::Custom("PathFinding"),
            ParameterValue::String("FloodFillPathFinding".to_string()),
        )]
    }
}

impl fmt::Display for BasicConfigurableScript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BasicConfigurableScript(UNITTYPE,EXPAND,)")
    }
}

/// Wrapper that corrects the choice-point bookkeeping of any
/// [`ConfigurableScript`].
///
/// Java's `getChoiceCombinations` stores the position of each [`Options`] in
/// the applicable collection, while `setChoices` indexes the enum array by the
/// value in the pair. The two only agree when the script returns every choice
/// point in ordinal order (as the two bundled scripts do). The wrapper keeps
/// the inner script's action generation and choices but enumerates
/// combinations with [`Options::id`] and applies defaults by id.
pub struct FixedChoicePointScript {
    inner: Box<dyn ConfigurableScript>,
}

impl FixedChoicePointScript {
    pub fn new(inner: Box<dyn ConfigurableScript>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &dyn ConfigurableScript {
        self.inner.as_ref()
    }
}

impl ConfigurableScript for FixedChoicePointScript {
    fn reset(&mut self) {
        self.inner.reset();
        self.set_default_choices();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn set_choices(&mut self, choices: &[Choice]) {
        self.inner.set_choices(choices);
    }

    fn set_default_choices(&mut self) {
        let defaults: Vec<Choice> = self
            .inner
            .get_all_choice_points()
            .iter()
            .filter_map(|point| point.options.first().map(|value| (point.id, *value)))
            .collect();
        self.inner.set_choices(&defaults);
    }

    fn choices(&self) -> &[i32] {
        self.inner.choices()
    }

    fn get_choice_combinations(&self, player: i32, gs: &GameState) -> Vec<ChoiceCombination> {
        choice_combinations_by_id(&self.inner.get_applicable_choice_points(player, gs))
    }

    fn get_applicable_choice_points(&self, player: i32, gs: &GameState) -> Vec<Options> {
        self.inner.get_applicable_choice_points(player, gs)
    }

    fn get_all_choice_points(&self) -> Vec<Options> {
        self.inner.get_all_choice_points()
    }

    fn initialize_choices(&mut self) {
        self.inner.initialize_choices();
    }

    fn clone_script(&self) -> Box<dyn ConfigurableScript> {
        Box::new(Self::new(self.inner.clone_script()))
    }

    fn name(&self) -> &'static str {
        "FixedChoicePointScript"
    }

    fn choice_point_names(&self) -> Vec<&'static str> {
        self.inner.choice_point_names()
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

// ---------------------------------------------------------------------------
// Move and MoveGenerator (PuppetBase.java)
// ---------------------------------------------------------------------------

/// Java's package-private `Move`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub choices: ChoiceCombination,
    pub player: i32,
}

impl Move {
    pub fn new(choices: ChoiceCombination, player: i32) -> Self {
        Self { choices, player }
    }

    pub fn to_string_with(&self, script: &dyn ConfigurableScript) -> String {
        let names = script.choice_point_names();
        let choices: Vec<String> = self
            .choices
            .iter()
            .map(|(point, value)| {
                format!("({},{})", names.get(*point).copied().unwrap_or("?"), value)
            })
            .collect();
        format!("choices: [{}], player: {}", choices.join(", "), self.player)
    }
}

/// Java's package-private `MoveGenerator`.
#[derive(Clone)]
struct MoveGenerator {
    choices: Vec<ChoiceCombination>,
    current: usize,
    player: i32,
}

impl MoveGenerator {
    fn new(choices: Vec<ChoiceCombination>, player: i32) -> Self {
        Self {
            choices,
            current: 0,
            player,
        }
    }

    fn has_next(&self) -> bool {
        self.current < self.choices.len()
    }

    fn swap_front(&mut self, best_move: &Move) {
        for i in 0..self.choices.len() {
            if self.choices[i] == best_move.choices {
                if i == 0 {
                    break;
                }
                self.choices.swap(i, 0);
                break;
            }
        }
    }

    fn next(&mut self) -> Move {
        let move_ = Move::new(self.choices[self.current].clone(), self.player);
        self.current += 1;
        move_
    }

    /// Java returns `choices.get(current - 1)`; calling it before `next()` throws
    /// an index-out-of-bounds exception. The panic documents the same use error.
    fn last(&self) -> Move {
        assert!(
            self.current > 0,
            "MoveGenerator.last() called before next()"
        );
        Move::new(self.choices[self.current - 1].clone(), self.player)
    }

    fn ab_cut(&mut self) {
        self.current = self.choices.len();
    }
}

// ---------------------------------------------------------------------------
// PuppetBase: budgets and simulation
// ---------------------------------------------------------------------------

/// Java's `PuppetBase`, holding the state shared by the two searches.
pub struct PuppetBase {
    time_budget: i32,
    iterations_budget: i32,
    plan_time: i32,
    plan_playouts: i32,
    step_playout_time: i32,
    plan: bool,

    evaluation: Arc<dyn EvaluationFunction>,
    script: Box<dyn ConfigurableScript>,
    last_search_frame: i32,
    last_search_time: Option<Instant>,
    frame_leaves: i64,
    total_leaves: i64,
    frame_start_time: Instant,
    frame_time: i64,
    total_time: i64,
}

impl PuppetBase {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_time_per_frame: i32,
        max_playouts_per_frame: i32,
        max_plan_time: i32,
        max_plan_playouts: i32,
        step_playout_time: i32,
        script: Box<dyn ConfigurableScript>,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        // Java has `assert(max_time_per_frame>=0 || max_playouts_per_frame>=0)`,
        // which is normally disabled; keep it a debug assertion for parity.
        debug_assert!(max_time_per_frame >= 0 || max_playouts_per_frame >= 0);
        let plan = max_plan_time >= 0 || max_plan_playouts >= 0;
        Self {
            time_budget: max_time_per_frame,
            iterations_budget: max_playouts_per_frame,
            plan_time: max_plan_time,
            plan_playouts: max_plan_playouts,
            step_playout_time,
            plan,
            evaluation,
            script,
            last_search_frame: -1,
            last_search_time: None,
            frame_leaves: 0,
            total_leaves: 0,
            frame_start_time: Instant::now(),
            frame_time: 0,
            total_time: 0,
        }
    }

    pub fn reset(&mut self) {
        self.last_search_frame = -1;
        self.last_search_time = None;
        self.script.reset();
        self.frame_leaves = 0;
        self.total_leaves = 0;
        self.frame_time = 0;
        self.total_time = 0;
    }

    fn plan_budget_expired(&self) -> bool {
        (self.plan_playouts >= 0 && self.total_leaves >= self.plan_playouts as i64)
            || (self.plan_time >= 0 && self.total_time > self.plan_time as i64)
    }

    fn frame_budget_expired(&self) -> bool {
        (self.iterations_budget >= 0 && self.frame_leaves >= self.iterations_budget as i64)
            || (self.time_budget >= 0 && self.frame_time > self.time_budget as i64)
    }

    pub fn get_plan_time_budget(&self) -> i32 {
        self.plan_time
    }

    /// Java's setter only changes the budget field and does **not** recompute the
    /// `PLAN` flag; a search constructed with both plan budgets negative stays in
    /// non-plan mode even after this call. Preserved.
    pub fn set_plan_time_budget(&mut self, value: i32) {
        self.plan_time = value;
    }

    pub fn get_plan_iterations_budget(&self) -> i32 {
        self.plan_playouts
    }

    /// See `set_plan_time_budget`: `PLAN` is not recomputed.
    pub fn set_plan_iterations_budget(&mut self, value: i32) {
        self.plan_playouts = value;
    }

    pub fn get_step_playout_time(&self) -> i32 {
        self.step_playout_time
    }

    pub fn set_step_playout_time(&mut self, value: i32) {
        self.step_playout_time = value;
    }
}

/// Java's `PuppetBase.simulate`. It uses `issue` (not `issueSafe`) and ignores
/// the return value, exactly like Java.
pub(crate) fn simulate<F1, F2>(
    gs: &mut GameState,
    mut ai1: F1,
    mut ai2: F2,
    player1: i32,
    player2: i32,
    time: i32,
) -> Result<()>
where
    F1: FnMut(i32, &GameState) -> Result<PlayerAction>,
    F2: FnMut(i32, &GameState) -> Result<PlayerAction>,
{
    debug_assert_ne!(player1, player2);
    let time_out = gs.get_time() + time;
    let mut gameover = gs.gameover();
    while !gameover && gs.get_time() < time_out {
        if gs.is_complete() {
            gameover = gs.cycle()?;
        } else {
            let mut pa1 = ai1(player1, gs)?;
            gs.issue(&mut pa1);
            let mut pa2 = ai2(player2, gs)?;
            gs.issue(&mut pa2);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PuppetGameState, TranspositionTable and CacheTable
// ---------------------------------------------------------------------------

const MAX_DEPTH: usize = 100;
const MAX_CHOICE_POINTS: usize = 10;
const MAX_CHOICES: usize = 10;

static ZOBRIST: OnceLock<Vec<i32>> = OnceLock::new();
/// A second, independent Zobrist table used only to validate that a table hit
/// found the *same* state. Java's tables trust the 31-bit hash alone; that can
/// return an unrelated cached state after a collision.
static ZOBRIST64: OnceLock<Vec<u64>> = OnceLock::new();
static PUPPET_RNG: Mutex<Option<JavaRandom>> = Mutex::new(None);
static PUPPET_RNG64: Mutex<Option<JavaRandom>> = Mutex::new(None);

fn puppet_random_next_int() -> i32 {
    let mut guard = PUPPET_RNG.lock().expect("puppet rng mutex poisoned");
    // Java uses `new Random()` (time-seeded) here, independently of the static
    // Zobrist table. Use a different fixed seed from `zobrist_table()` so the
    // root hashes and Zobrist keys are not correlated.
    guard
        .get_or_insert_with(|| JavaRandom::new(0x5EED_1234))
        .next_int(i32::MAX)
}

fn puppet_random_next_u64() -> u64 {
    let mut guard = PUPPET_RNG64.lock().expect("puppet rng64 mutex poisoned");
    let rng = guard.get_or_insert_with(|| JavaRandom::new(0x5EED_5678));
    let high = rng.next_int(i32::MAX) as u64;
    let low = rng.next_int(i32::MAX) as u64;
    (high << 31) | low
}

fn zobrist_table() -> &'static [i32] {
    ZOBRIST.get_or_init(|| {
        // Java fills this static table with `new Random()` (time-seeded). A fixed
        // seed keeps Rust runs reproducible. These values only choose table
        // slots and are validated by `ZOBRIST64` before a hit is trusted.
        let mut rng = JavaRandom::new(0);
        let size = MAX_DEPTH * 2 * MAX_CHOICE_POINTS * MAX_CHOICES;
        let mut table = vec![0i32; size];
        for value in &mut table {
            *value = rng.next_int(i32::MAX);
        }
        table
    })
}

fn zobrist_table64() -> &'static [u64] {
    ZOBRIST64.get_or_init(|| {
        let mut rng = JavaRandom::new(0x5EED_9ABC);
        let size = MAX_DEPTH * 2 * MAX_CHOICE_POINTS * MAX_CHOICES;
        let mut table = vec![0u64; size];
        for value in &mut table {
            let high = rng.next_int(i32::MAX) as u64;
            let low = rng.next_int(i32::MAX) as u64;
            *value = (high << 31) | low;
        }
        table
    })
}

#[inline]
fn zobrist(depth: usize, player: usize, point: usize, choice: usize) -> i32 {
    // Java indexes arrays directly; out-of-range values throw. Keep the panic.
    let index = (((depth * 2 + player) * MAX_CHOICE_POINTS) + point) * MAX_CHOICES + choice;
    zobrist_table()[index]
}

#[inline]
fn zobrist64(depth: usize, player: usize, point: usize, choice: usize) -> u64 {
    let index = (((depth * 2 + player) * MAX_CHOICE_POINTS) + point) * MAX_CHOICES + choice;
    zobrist_table64()[index]
}

/// Java's `PuppetGameState`.
///
/// The copy constructor shares the `GameState` reference in Java; `Rc` models
/// that. The hash is a 31-bit random value combined with a Zobrist table.
#[derive(Clone, Debug)]
pub struct PuppetGameState {
    gs: Rc<GameState>,
    hash: i32,
    /// Independent verification hash. It is not used for slot selection; it
    /// rejects false 31-bit-hash hits in `CacheTable`/`TranspositionTable`.
    ///
    /// Java trusts the 31-bit hash alone. With the deterministic seed values
    /// used by this port, a stale cache hit at cycle 50 of the two-worker state
    /// returned a different `PuppetGameState` and flipped the ABCD plan from
    /// Worker to Light. The second hash keeps Java's table layout (slot selection
    /// still uses `hash`) while making a hit mean "same state".
    hash64: u64,
}

impl PuppetGameState {
    pub fn new(gs: &GameState) -> Self {
        Self {
            // Java clones the incoming state in the constructor.
            gs: Rc::new(gs.clone()),
            hash: puppet_random_next_int(),
            hash64: puppet_random_next_u64(),
        }
    }

    /// Takes ownership of an already-cloned `GameState` (the equivalent of
    /// Java's `new PuppetGameState(gs.clone())` where the clone is made by the
    /// caller) without cloning it a second time.
    fn from_owned(gs: GameState) -> Self {
        Self {
            gs: Rc::new(gs),
            hash: puppet_random_next_int(),
            hash64: puppet_random_next_u64(),
        }
    }

    /// Java's `PuppetGameState(PuppetGameState gs)` copy constructor.
    pub fn copy_of(old: &Self) -> Self {
        Self {
            gs: Rc::clone(&old.gs),
            hash: old.hash,
            hash64: old.hash64,
        }
    }

    /// Java's
    /// `PuppetGameState(PuppetGameState oldState, GameState newState, int depth, Move move1, Move move2)`.
    pub fn from_parent(
        old_state: &Self,
        new_state: GameState,
        depth: i32,
        move1: &Move,
        move2: &Move,
    ) -> Self {
        let hash = Self::xor_hash(old_state.hash, depth, move1, move2);
        let hash64 = Self::xor_hash64(old_state.hash64, depth, move1, move2);
        Self {
            gs: Rc::new(new_state),
            hash,
            hash64,
        }
    }

    fn xor_hash(mut hash: i32, depth: i32, move1: &Move, move2: &Move) -> i32 {
        for (point, choice) in &move1.choices {
            hash ^= zobrist(depth as usize, 0, *point, *choice as usize);
        }
        for (point, choice) in &move2.choices {
            hash ^= zobrist((depth + 1) as usize, 1, *point, *choice as usize);
        }
        hash
    }

    fn xor_hash64(mut hash: u64, depth: i32, move1: &Move, move2: &Move) -> u64 {
        for (point, choice) in &move1.choices {
            hash ^= zobrist64(depth as usize, 0, *point, *choice as usize);
        }
        for (point, choice) in &move2.choices {
            hash ^= zobrist64((depth + 1) as usize, 1, *point, *choice as usize);
        }
        hash
    }

    pub fn get_hash(&self) -> i32 {
        self.hash
    }

    pub fn get_hash64(&self) -> u64 {
        self.hash64
    }

    pub fn get_hash_with_move(&self, depth: i32, move_: &Move) -> i32 {
        let mut hash = self.hash;
        for (point, choice) in &move_.choices {
            hash ^= zobrist(depth as usize, 0, *point, *choice as usize);
        }
        hash
    }

    pub fn get_hash_with_move64(&self, depth: i32, move_: &Move) -> u64 {
        let mut hash = self.hash64;
        for (point, choice) in &move_.choices {
            hash ^= zobrist64(depth as usize, 0, *point, *choice as usize);
        }
        hash
    }

    pub fn game_state(&self) -> &GameState {
        &self.gs
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Entry {
    best_move: Option<Move>,
    hash: i32,
    hash64: u64,
    // Java stores value/height/exact/upper but never reads them.
    #[allow(dead_code)]
    value: f32,
    #[allow(dead_code)]
    height: i32,
    #[allow(dead_code)]
    exact: bool,
    #[allow(dead_code)]
    upper: bool,
}

impl Default for Entry {
    fn default() -> Self {
        Self {
            best_move: None,
            hash: 0,
            hash64: 0,
            value: 0.0,
            height: 0,
            exact: false,
            upper: false,
        }
    }
}

/// Java's `TranspositionTable`.
#[derive(Clone)]
pub struct TranspositionTable {
    entries: Vec<Option<Entry>>,
}

impl TranspositionTable {
    pub fn new(size: usize) -> Self {
        Self {
            entries: vec![None; size],
        }
    }

    fn classify(value: f32, alpha: f32, beta: f32) -> (bool, bool) {
        if value <= alpha {
            (false, true)
        } else if value >= beta {
            (false, false)
        } else {
            (true, false)
        }
    }

    pub(crate) fn store(
        &mut self,
        orig_state: &PuppetGameState,
        best_move: &Move,
        value: f32,
        alpha: f32,
        beta: f32,
        height: i32,
    ) {
        let (exact, upper) = Self::classify(value, alpha, beta);
        let pos = orig_state.get_hash() as usize % self.entries.len();
        self.entries[pos] = Some(Entry {
            best_move: Some(best_move.clone()),
            hash: orig_state.get_hash(),
            hash64: orig_state.get_hash64(),
            value,
            height,
            exact,
            upper,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store_with_move(
        &mut self,
        orig_state: &PuppetGameState,
        depth: i32,
        move_: &Move,
        best_move: &Move,
        value: f32,
        alpha: f32,
        beta: f32,
        height: i32,
    ) {
        let (exact, upper) = Self::classify(value, alpha, beta);
        let hash = orig_state.get_hash_with_move(depth, move_);
        let hash64 = orig_state.get_hash_with_move64(depth, move_);
        let pos = hash as usize % self.entries.len();
        self.entries[pos] = Some(Entry {
            best_move: Some(best_move.clone()),
            hash,
            hash64,
            value,
            height,
            exact,
            upper,
        });
    }

    /// Java returns a default `Entry` (with a null move) when hash 0 happens to
    /// match an untouched slot; that would NPE at the caller. `None` is used for
    /// untouched slots instead (documented adaptation).
    pub(crate) fn lookup(&self, state: &PuppetGameState) -> Option<&Entry> {
        let entry = self.entries[state.get_hash() as usize % self.entries.len()].as_ref()?;
        (entry.hash == state.get_hash() && entry.hash64 == state.get_hash64()).then_some(entry)
    }

    pub(crate) fn lookup_with_move(
        &self,
        state: &PuppetGameState,
        depth: i32,
        move_: &Move,
    ) -> Option<&Entry> {
        let hash = state.get_hash_with_move(depth, move_);
        let hash64 = state.get_hash_with_move64(depth, move_);
        let entry = self.entries[hash as usize % self.entries.len()].as_ref()?;
        (entry.hash == hash && entry.hash64 == hash64).then_some(entry)
    }
}

/// Java's `CacheEntry` wrapper is flattened into `Option<PuppetGameState>`;
/// Java's unset entries hold a null `_state` and are checked explicitly.
/// Java's `CacheTable`.
#[derive(Clone)]
pub struct CacheTable {
    entries: Vec<Option<PuppetGameState>>,
}

impl CacheTable {
    pub fn new(size: usize) -> Self {
        Self {
            entries: vec![None; size],
        }
    }

    pub fn store(&mut self, _orig_state: &PuppetGameState, new_state: PuppetGameState) {
        let pos = new_state.get_hash() as usize % self.entries.len();
        self.entries[pos] = Some(new_state);
    }

    pub fn lookup(
        &self,
        state: &PuppetGameState,
        depth: i32,
        move1: &Move,
        move2: &Move,
    ) -> Option<PuppetGameState> {
        let hash = PuppetGameState::xor_hash(state.get_hash(), depth, move1, move2);
        let hash64 = PuppetGameState::xor_hash64(state.get_hash64(), depth, move1, move2);
        let entry = self.entries[hash as usize % self.entries.len()].as_ref()?;
        if entry.get_hash() == hash && entry.get_hash64() == hash64 {
            Some(entry.clone())
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// PuppetNoPlan
// ---------------------------------------------------------------------------

/// The abstract `PuppetBase` operations used by [`PuppetNoPlan`].
pub trait PuppetAlgorithm: AI + AIWithComputationBudget {
    fn start_new_computation_state(&mut self, player: i32, gs: &GameState) -> Result<()>;
    fn compute_during_one_game_frame(&mut self) -> Result<()>;
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction>;
    fn clone_puppet(&self) -> Box<dyn PuppetAlgorithm>;
    /// Diagnostic/accessor for the plan found by the last search.
    fn plan_choices(&self) -> ChoiceCombination {
        Vec::new()
    }
}

/// Java's `PuppetNoPlan`.
pub struct PuppetNoPlan {
    puppet: Box<dyn PuppetAlgorithm>,
}

impl PuppetNoPlan {
    pub fn new(utt: &UnitTypeTable) -> Self {
        // Java: new PuppetSearchAB(100, -1, -1, -1, 100, BasicConfigurableScript, SimpleSqrtEvaluationFunction3)
        let script = Box::new(BasicConfigurableScript::new(utt));
        let evaluation = Arc::new(SimpleSqrtEvaluationFunction::number3());
        let puppet = PuppetSearchAB::with_budgets(100, -1, -1, -1, 100, script, evaluation);
        Self {
            puppet: Box::new(puppet),
        }
    }

    /// Convenience preserved from the previous Rust API: wrap a custom script in
    /// the default non-plan ABCD controller.
    pub fn with_script(script: Box<dyn ConfigurableScript>) -> Self {
        let evaluation = Arc::new(SimpleSqrtEvaluationFunction::number3());
        let puppet = PuppetSearchAB::with_budgets(100, -1, -1, -1, 100, script, evaluation);
        Self {
            puppet: Box::new(puppet),
        }
    }

    pub fn with_puppet(puppet: Box<dyn PuppetAlgorithm>) -> Self {
        Self { puppet }
    }

    pub fn puppet(&self) -> &dyn PuppetAlgorithm {
        self.puppet.as_ref()
    }

    /// Choices of the plan computed by the last search (diagnostics/tests).
    pub fn plan_choices(&self) -> ChoiceCombination {
        self.puppet.plan_choices()
    }

    fn clone_no_plan(&self) -> Self {
        Self {
            puppet: self.puppet.clone_puppet(),
        }
    }
}

impl AI for PuppetNoPlan {
    fn reset(&mut self) {
        self.puppet.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.puppet.start_new_computation_state(player, gs)?;
            self.puppet.compute_during_one_game_frame()?;
            self.puppet.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            puppet: self.puppet.clone_puppet(),
        })
    }

    fn name(&self) -> &'static str {
        "PuppetNoPlan"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.puppet.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.puppet.statistics_string()
    }
}

impl AIWithComputationBudget for PuppetNoPlan {
    fn time_budget(&self) -> i32 {
        self.puppet.time_budget()
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.puppet.set_time_budget(milliseconds);
    }

    fn iterations_budget(&self) -> i32 {
        self.puppet.iterations_budget()
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.puppet.set_iterations_budget(iterations);
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            puppet: self.puppet.clone_puppet(),
        })
    }
}

impl InterruptibleAI for PuppetNoPlan {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.puppet.start_new_computation_state(player, &gs)
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.puppet.compute_during_one_game_frame()
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.puppet.get_best_action_so_far()
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(Self {
            puppet: self.puppet.clone_puppet(),
        })
    }
}

impl fmt::Display for PuppetNoPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PuppetNoPlan({})", self.puppet.name())
    }
}

// ---------------------------------------------------------------------------
// PuppetSearchAB
// ---------------------------------------------------------------------------

type AbNodeRef = Rc<RefCell<AbcdNode>>;

#[derive(Clone, Debug)]
struct AbcdResult {
    m: Move,
    score: f32,
}

struct AbcdNode {
    gs: PuppetGameState,
    prev_move: Option<Move>,
    alpha: f32,
    beta: f32,
    depth: i32,
    next_player_in_simultaneous_node: i32,
    /// Java builds the move generator in the `ABCDNode` constructor. The
    /// generator is only read when the node is expanded, so Rust defers it:
    /// nodes created at `maxDepth` (the majority, they are evaluated as leaves)
    /// and game-over nodes never compute their choice combinations. The
    /// computation is side-effect free, so search order, leaf counts and all
    /// statistics are unchanged.
    next_moves: Option<MoveGenerator>,
    best: Option<AbcdResult>,
    following: Option<AbNodeRef>,
}

impl AbcdNode {
    fn new(
        gs: PuppetGameState,
        prev_move: Option<Move>,
        alpha: f32,
        beta: f32,
        depth: i32,
        next_player_in_simultaneous_node: i32,
    ) -> Self {
        Self {
            gs,
            prev_move,
            alpha,
            beta,
            depth,
            next_player_in_simultaneous_node,
            next_moves: None,
            best: None,
            following: None,
        }
    }

    fn to_move(&self) -> i32 {
        if let Some(prev) = &self.prev_move {
            1 - prev.player
        } else {
            self.next_player_in_simultaneous_node
        }
    }

    fn ensure_next_moves(&mut self, script: &dyn ConfigurableScript) {
        if self.next_moves.is_none() {
            let to_move = self.to_move();
            let combinations = script.get_choice_combinations(to_move, self.gs.game_state());
            self.next_moves = Some(MoveGenerator::new(combinations, to_move));
        }
    }

    fn moves(&self) -> &MoveGenerator {
        self.next_moves
            .as_ref()
            .expect("ABCD node expanded without initializing its moves")
    }

    fn moves_mut(&mut self) -> &mut MoveGenerator {
        self.next_moves
            .as_mut()
            .expect("ABCD node expanded without initializing its moves")
    }

    fn set_result(&mut self, result: AbcdResult, node: &AbNodeRef, is_max_player: bool) {
        if let Some(best) = self.best.as_mut() {
            if is_max_player {
                // Java uses the *previous* best score to update alpha (before
                // considering `result`). Preserved.
                let previous_best = best.score;
                self.alpha = self.alpha.max(previous_best);
                if result.score > best.score {
                    *best = result;
                    self.following = Some(Rc::clone(node));
                }
            } else {
                let previous_best = best.score;
                self.beta = self.beta.min(previous_best);
                if result.score < best.score {
                    *best = result;
                    self.following = Some(Rc::clone(node));
                }
            }
        } else {
            self.best = Some(result);
            self.following = Some(Rc::clone(node));
        }
        if self.alpha >= self.beta {
            if let Some(next_moves) = self.next_moves.as_mut() {
                next_moves.ab_cut();
            }
        }
    }

    /// Independent copy used by the corrected clone. Game states are immutable
    /// behind their `Rc`, so sharing them is safe; the mutable search links
    /// (`best`, `following`, generator cursor) are new values.
    fn deep_clone(node: &AbNodeRef) -> AbNodeRef {
        let n = node.borrow();
        let following = n.following.as_ref().map(Self::deep_clone);
        Rc::new(RefCell::new(Self {
            gs: n.gs.clone(),
            prev_move: n.prev_move.clone(),
            alpha: n.alpha,
            beta: n.beta,
            depth: n.depth,
            next_player_in_simultaneous_node: n.next_player_in_simultaneous_node,
            next_moves: n.next_moves.clone(),
            best: n.best.clone(),
            following,
        }))
    }
}

#[derive(Clone)]
struct AbPlan {
    node: Option<AbNodeRef>,
}

impl AbPlan {
    fn new(node: Option<AbNodeRef>) -> Self {
        Self { node }
    }

    fn deep_clone(&self) -> Self {
        Self::new(self.node.as_ref().map(AbcdNode::deep_clone))
    }

    fn update(&mut self, gs: &GameState, max_player: i32, step_playout_time: i32) {
        while let Some(node) = self.node.clone() {
            let (time, is_max_player, following) = {
                let n = node.borrow();
                (
                    n.gs.game_state().get_time(),
                    n.to_move() == max_player,
                    n.following.clone(),
                )
            };
            if (gs.get_time() - time) > step_playout_time || !is_max_player {
                self.node = following;
            } else {
                break;
            }
        }
    }

    fn get_choices(&self) -> ChoiceCombination {
        if self.valid() {
            self.node
                .as_ref()
                .and_then(|node| {
                    node.borrow()
                        .best
                        .as_ref()
                        .map(|best| best.m.choices.clone())
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    fn valid(&self) -> bool {
        self.node
            .as_ref()
            .is_some_and(|node| node.borrow().best.is_some())
    }

    fn to_string_with(&self, script: &dyn ConfigurableScript) -> String {
        self.node
            .as_ref()
            .map(|node| abcd_node_to_string(node, script))
            .unwrap_or_default()
    }
}

fn abcd_node_to_string(node: &AbNodeRef, script: &dyn ConfigurableScript) -> String {
    let n = node.borrow();
    let best = match &n.best {
        Some(result) => format!(
            "{}, score: {}",
            result.m.to_string_with(script),
            result.score
        ),
        None => "null".to_string(),
    };
    let following = n
        .following
        .as_ref()
        .map(|following| abcd_node_to_string(following, script))
        .unwrap_or_default();
    format!(
        " time:{} {}\n{}",
        n.gs.game_state().get_time(),
        best,
        following
    )
}

/// Java's `PuppetSearchAB` (full ABCD search).
pub struct PuppetSearchAB {
    base: PuppetBase,
    debug: i32,
    depth: i32,
    max_player: i32,
    stack: Vec<AbNodeRef>,
    head: Option<AbNodeRef>,
    last_finished_head: Option<AbNodeRef>,
    current_plan: AbPlan,
    tt_table: TranspositionTable,
    ct_table: CacheTable,
    tt_enabled: bool,
    ct_enabled: bool,
    tt_hits: i32,
    tt_queries: i32,
    ct_hits: i32,
    ct_queries: i32,
    reached: bool,
    /// Opt into the `PuppetSearchABFixed` corrections. The faithful
    /// `PuppetSearchAB` is always constructed with `false`.
    fixed: bool,

    all_leaves: i64,
    all_time: i64,
    all_depth: i64,
    all_searches: i64,
}

impl PuppetSearchAB {
    pub fn new(utt: &UnitTypeTable) -> Self {
        let script = Box::new(BasicConfigurableScript::new(utt));
        let evaluation = Arc::new(SimpleSqrtEvaluationFunction::number3());
        Self::with_budgets(100, -1, 5000, -1, 100, script, evaluation)
    }

    pub fn with_budgets(
        max_time_per_frame: i32,
        max_playouts_per_frame: i32,
        max_plan_time: i32,
        max_plan_playouts: i32,
        playout_time: i32,
        script: Box<dyn ConfigurableScript>,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        Self {
            base: PuppetBase::new(
                max_time_per_frame,
                max_playouts_per_frame,
                max_plan_time,
                max_plan_playouts,
                playout_time,
                script,
                evaluation,
            ),
            debug: 0,
            depth: 0,
            max_player: -1,
            stack: Vec::new(),
            head: None,
            last_finished_head: None,
            current_plan: AbPlan::new(None),
            tt_table: TranspositionTable::new(100_000),
            ct_table: CacheTable::new(100_000),
            tt_enabled: true,
            ct_enabled: true,
            tt_hits: 0,
            tt_queries: 0,
            ct_hits: 0,
            ct_queries: 0,
            reached: false,
            fixed: false,
            all_leaves: 0,
            all_time: 0,
            all_depth: 0,
            all_searches: 0,
        }
    }

    pub fn debug(&self) -> i32 {
        self.debug
    }

    pub fn set_debug(&mut self, debug: i32) {
        self.debug = debug;
    }

    pub fn get_plan_time_budget(&self) -> i32 {
        self.base.get_plan_time_budget()
    }

    pub fn set_plan_time_budget(&mut self, value: i32) {
        self.base.set_plan_time_budget(value);
    }

    pub fn get_plan_iterations_budget(&self) -> i32 {
        self.base.get_plan_iterations_budget()
    }

    pub fn set_plan_iterations_budget(&mut self, value: i32) {
        self.base.set_plan_iterations_budget(value);
    }

    pub fn get_step_playout_time(&self) -> i32 {
        self.base.get_step_playout_time()
    }

    pub fn set_step_playout_time(&mut self, value: i32) {
        self.base.set_step_playout_time(value);
    }

    pub fn get_evaluation_function(&self) -> &dyn EvaluationFunction {
        self.base.evaluation.as_ref()
    }

    pub fn set_evaluation_function(&mut self, evaluation: Arc<dyn EvaluationFunction>) {
        self.base.evaluation = evaluation;
    }

    /// Diagnostic/accessor for the plan found by the last search.
    pub fn plan_choices(&self) -> ChoiceCombination {
        self.current_plan.get_choices()
    }

    pub fn plan_valid(&self) -> bool {
        self.current_plan.valid()
    }

    pub fn clear_stats(&mut self) {
        self.all_time = 0;
        self.all_leaves = 0;
        self.all_depth = 0;
        // Java resets the counter to -1, so the first search makes it zero and
        // statisticsString either divides by zero or prints "-". The fixed
        // variant counts completed searches from zero.
        self.all_searches = if self.fixed { 0 } else { -1 };
    }

    fn search_done(&self) -> bool {
        self.base.plan && self.base.plan_budget_expired()
    }

    /// Java's `startNewComputation(int, GameState)`. Java's callers pass a cloned
    /// state; `PuppetGameState::from_owned` takes that clone over instead of
    /// deep-cloning it a second time.
    pub fn start_new_computation(&mut self, player: i32, gs: GameState) {
        self.max_player = player;
        let root_state = PuppetGameState::from_owned(gs);
        self.base.last_search_frame = root_state.game_state().get_time();
        self.base.last_search_time = Some(Instant::now());
        self.stack.clear();
        let root = AbcdNode::new(root_state, None, -VICTORY, VICTORY, 0, self.max_player);
        let root = Rc::new(RefCell::new(root));
        self.stack.push(Rc::clone(&root));
        self.head = Some(root);

        self.all_leaves += self.base.total_leaves;
        self.all_time += self.base.total_time;
        self.all_depth += self.depth as i64;
        self.all_searches += 1;
        self.base.total_leaves = 0;
        self.base.total_time = 0;
        self.depth = 0;
    }

    /// Java's `getBestActionSoFar`.
    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        // Java asserts !PLAN, but assertions are disabled by default; keep the
        // operation runnable in debug builds as well.
        if std::env::var_os("AI_PUPPET_DEBUG").is_some() {
            let time = self
                .head
                .as_ref()
                .map(|head| head.borrow().gs.game_state().get_time())
                .unwrap_or(-1);
            eprintln!(
                "PUPPET_CHOICES {} {} {:?} valid={} leaves={}",
                time,
                self.max_player,
                self.current_plan.get_choices(),
                self.current_plan.valid(),
                self.base.total_leaves
            );
        }
        self.base.script.set_default_choices();
        let choices = self.current_plan.get_choices();
        self.base.script.set_choices(&choices);
        let head = self
            .head
            .as_ref()
            .ok_or_else(|| Error::Invalid("PuppetSearchAB has no search head".to_string()))?;
        let gs = Rc::clone(&head.borrow().gs.gs);
        self.base.script.get_action(self.max_player, &gs)
    }

    /// Java's `computeDuringOneGameFrame`.
    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.base.frame_start_time = Instant::now();
        let mut prev = self.base.frame_start_time;
        self.base.frame_leaves = 0;
        // Note: like Java, `frame_time` is not reset here. `iterative_abcd`
        // observes the previous frame's value in its loop condition until the
        // first node updates it.

        loop {
            if self.depth == 0 {
                self.depth += 2;
                self.reached = false;
            } else if self.stack.is_empty() {
                if !self.reached {
                    break;
                }
                self.last_finished_head = self.head.clone();
                if self.debug >= 2 {
                    let script = self.base.script.as_ref();
                    if let Some(head) = &self.last_finished_head {
                        println!(
                            "ABCD:\n{} in {} ms, leaves: {}, depth: {}",
                            abcd_node_to_string(head, script),
                            self.base.total_time,
                            self.base.total_leaves,
                            self.depth
                        );
                    }
                }
                self.depth += 2;
                let head_gs = self
                    .head
                    .as_ref()
                    .map(|head| PuppetGameState::copy_of(&head.borrow().gs));
                let Some(head_gs) = head_gs else {
                    break;
                };
                let root = AbcdNode::new(head_gs, None, -VICTORY, VICTORY, 0, self.max_player);
                let root = Rc::new(RefCell::new(root));
                self.stack.push(Rc::clone(&root));
                self.head = Some(root);
                self.reached = false;
            }

            self.iterative_abcd(self.depth)?;

            if self.stack.is_empty() {
                self.last_finished_head = self.head.clone();
            }

            let next = Instant::now();
            self.base.total_time += (next - prev).as_millis() as i64;
            prev = next;
            self.base.frame_time = (prev - self.base.frame_start_time).as_millis() as i64;

            if self.base.frame_budget_expired() || self.search_done() {
                break;
            }
        }

        if !self.base.plan {
            self.current_plan = AbPlan::new(self.last_finished_head.clone());
        }
        if self.search_done() {
            if self.debug >= 1 {
                println!(
                    "{}/{} TT, {}/{} CT",
                    self.tt_hits, self.tt_queries, self.ct_hits, self.ct_queries
                );
            }
            self.stack.clear();
            self.current_plan = AbPlan::new(self.last_finished_head.clone());
            if self.debug >= 1 {
                println!(
                    "ABCD:\n{} in {} ms, wall time: {} ms, leaves: {}",
                    self.current_plan.to_string_with(self.base.script.as_ref()),
                    self.base.total_time,
                    self.base
                        .last_search_time
                        .map(|start| start.elapsed().as_millis())
                        .unwrap_or(0),
                    self.base.total_leaves
                );
            }
        }
        Ok(())
    }

    fn iterative_abcd(&mut self, max_depth: i32) -> Result<()> {
        // Java: assert(maxDepth%2==0).
        debug_assert_eq!(max_depth % 2, 0);
        if self.debug >= 2 {
            if let Some(head) = &self.head {
                println!("ABCD at {}", head.borrow().gs.game_state().get_time());
            }
        }

        while !self.stack.is_empty() && !self.base.frame_budget_expired() && !self.search_done() {
            let current = Rc::clone(self.stack.last().expect("non-empty stack"));
            let prev_move_is_none = current.borrow().prev_move.is_none();

            if prev_move_is_none {
                // first side to choose a move
                let (depth, gameover) = {
                    let c = current.borrow();
                    (c.depth, c.gs.game_state().gameover())
                };
                if depth == max_depth || gameover {
                    // evaluate
                    if depth == max_depth {
                        self.reached = true;
                    }
                    self.base.frame_leaves += 1;
                    self.base.total_leaves += 1;
                    self.stack.pop();
                    // Java calls stack.peek() unconditionally and throws when a
                    // game-over root is evaluated; the panic preserves that.
                    let parent = Rc::clone(self.stack.last().expect("ABCD parent"));
                    let score = self.base.evaluation.evaluate(
                        self.max_player,
                        1 - self.max_player,
                        current.borrow().gs.game_state(),
                    );
                    let (last_move, is_max_player) = {
                        let p = parent.borrow();
                        (p.moves().last(), p.to_move() == self.max_player)
                    };
                    parent.borrow_mut().set_result(
                        AbcdResult {
                            m: last_move,
                            score,
                        },
                        &current,
                        is_max_player,
                    );
                } else {
                    {
                        let script = self.base.script.as_ref();
                        current.borrow_mut().ensure_next_moves(script);
                    }
                    if current.borrow().moves().has_next() {
                        // check children
                        if self.tt_enabled && current.borrow().moves().current == 0 {
                            // if first child, check TT first
                            let state = current.borrow().gs.clone();
                            let best_move = self
                                .tt_table
                                .lookup(&state)
                                .and_then(|entry| entry.best_move.clone());
                            self.tt_queries += 1;
                            if let Some(best_move) = best_move {
                                current.borrow_mut().moves_mut().swap_front(&best_move);
                                self.tt_hits += 1;
                            }
                        }
                        let move_ = current.borrow_mut().moves_mut().next();
                        let (alpha, beta, depth, next_player) = {
                            let c = current.borrow();
                            (c.alpha, c.beta, c.depth, c.next_player_in_simultaneous_node)
                        };
                        let child = AbcdNode::new(
                            PuppetGameState::copy_of(&current.borrow().gs),
                            Some(move_),
                            alpha,
                            beta,
                            depth + 1,
                            1 - next_player,
                        );
                        self.stack.push(Rc::new(RefCell::new(child)));
                    } else {
                        // all children checked, return up
                        self.stack.pop();
                        let (best, alpha, beta, depth) = {
                            let c = current.borrow();
                            let best = c
                                .best
                                .clone()
                                .expect("ABCD node finished without a best result");
                            (best, c.alpha, c.beta, c.depth)
                        };
                        if let Some(parent) = self.stack.last() {
                            let (last_move, is_max_player) = {
                                let p = parent.borrow();
                                (p.moves().last(), p.to_move() == self.max_player)
                            };
                            parent.borrow_mut().set_result(
                                AbcdResult {
                                    m: last_move,
                                    score: best.score,
                                },
                                &current,
                                is_max_player,
                            );
                        }
                        if self.tt_enabled {
                            let state = current.borrow().gs.clone();
                            self.tt_table.store(
                                &state,
                                &best.m,
                                best.score,
                                alpha,
                                beta,
                                max_depth - depth,
                            );
                        }
                    }
                }
            } else {
                // second side to choose a move
                {
                    let script = self.base.script.as_ref();
                    current.borrow_mut().ensure_next_moves(script);
                }
                if current.borrow().moves().has_next() {
                    let (depth, prev_move, next_player) = {
                        let c = current.borrow();
                        (
                            c.depth,
                            c.prev_move.clone().expect("second-side node has prev move"),
                            c.next_player_in_simultaneous_node,
                        )
                    };
                    if self.tt_enabled && current.borrow().moves().current == 0 {
                        // if first child, check TT first
                        let state = current.borrow().gs.clone();
                        let best_move = self
                            .tt_table
                            .lookup_with_move(&state, depth, &prev_move)
                            .and_then(|entry| entry.best_move.clone());
                        self.tt_queries += 1;
                        if let Some(best_move) = best_move {
                            current.borrow_mut().moves_mut().swap_front(&best_move);
                            self.tt_hits += 1;
                        }
                    }
                    let next = current.borrow_mut().moves_mut().next();

                    let mut gs2 = None;
                    if self.ct_enabled {
                        let state = current.borrow().gs.clone();
                        let entry = self.ct_table.lookup(&state, depth - 1, &prev_move, &next);
                        self.ct_queries += 1;
                        if let Some(entry) = entry {
                            gs2 = Some(entry);
                            self.ct_hits += 1;
                        }
                    }

                    let gs2 = if let Some(gs2) = gs2 {
                        gs2
                    } else {
                        let state = current.borrow().gs.clone();
                        let mut gs_temp = (*state.gs).clone();
                        let mut sc1 = self.base.script.clone_script();
                        sc1.reset();
                        let mut sc2 = self.base.script.clone_script();
                        sc2.reset();
                        sc1.set_choices(&prev_move.choices);
                        sc2.set_choices(&next.choices);
                        simulate(
                            &mut gs_temp,
                            |p, g| sc1.get_action(p, g),
                            |p, g| sc2.get_action(p, g),
                            prev_move.player,
                            next.player,
                            self.base.step_playout_time,
                        )?;
                        let new_state = PuppetGameState::from_parent(
                            &state,
                            gs_temp,
                            depth - 1,
                            &prev_move,
                            &next,
                        );
                        if self.ct_enabled {
                            self.ct_table.store(&state, new_state.clone());
                        }
                        new_state
                    };

                    let (alpha, beta) = {
                        let c = current.borrow();
                        (c.alpha, c.beta)
                    };
                    // Quirk: Java passes `current.nextPlayerInSimultaneousNode`
                    // unchanged here (it is not XORed with 1 like the first-side
                    // expansion), so depth 2 starts with the same player that
                    // made the previous move. Preserved in the faithful variant;
                    // the fixed search advances to the other player.
                    let child_next_player = next_after_second_move(self.fixed, next_player);
                    let child = AbcdNode::new(gs2, None, alpha, beta, depth + 1, child_next_player);
                    self.stack.push(Rc::new(RefCell::new(child)));
                } else {
                    // all children checked, return up
                    self.stack.pop();
                    let (best, alpha, beta, depth, prev_move) = {
                        let c = current.borrow();
                        (
                            c.best
                                .clone()
                                .expect("ABCD node finished without a best result"),
                            c.alpha,
                            c.beta,
                            c.depth,
                            c.prev_move.clone().expect("second-side node has prev move"),
                        )
                    };
                    let parent = Rc::clone(
                        self.stack
                            .last()
                            .expect("second-side node always has a parent"),
                    );
                    let (last_move, is_max_player) = {
                        let p = parent.borrow();
                        (p.moves().last(), p.to_move() == self.max_player)
                    };
                    parent.borrow_mut().set_result(
                        AbcdResult {
                            m: last_move,
                            score: best.score,
                        },
                        &current,
                        is_max_player,
                    );
                    if self.tt_enabled {
                        let state = current.borrow().gs.clone();
                        self.tt_table.store_with_move(
                            &state,
                            depth,
                            &prev_move,
                            &best.m,
                            best.score,
                            alpha,
                            beta,
                            max_depth - depth,
                        );
                    }
                }
            }

            self.base.frame_time = self.base.frame_start_time.elapsed().as_millis() as i64;
        }
        Ok(())
    }

    fn clone_search(&self) -> Self {
        // Java's clone is documented as broken: it copies the plan and the last
        // search frame/time, but not the stack, head, depth, tables or statistics.
        let mut clone = Self::with_budgets(
            self.base.time_budget,
            self.base.iterations_budget,
            self.base.plan_time,
            self.base.plan_playouts,
            self.base.step_playout_time,
            self.base.script.clone_script(),
            Arc::clone(&self.base.evaluation),
        );
        clone.base.last_search_frame = self.base.last_search_frame;
        clone.base.last_search_time = self.base.last_search_time;
        if !self.fixed {
            clone.current_plan = self.current_plan.clone();
            return clone;
        }

        // Corrected clone: a full snapshot that can continue the search.
        clone.debug = self.debug;
        clone.depth = self.depth;
        clone.max_player = self.max_player;
        clone.stack = self.stack.iter().map(AbcdNode::deep_clone).collect();
        clone.head = self.head.as_ref().map(AbcdNode::deep_clone);
        clone.last_finished_head = self.last_finished_head.as_ref().map(AbcdNode::deep_clone);
        clone.current_plan = self.current_plan.deep_clone();
        clone.tt_table = self.tt_table.clone();
        clone.ct_table = self.ct_table.clone();
        clone.tt_enabled = self.tt_enabled;
        clone.ct_enabled = self.ct_enabled;
        clone.tt_hits = self.tt_hits;
        clone.tt_queries = self.tt_queries;
        clone.ct_hits = self.ct_hits;
        clone.ct_queries = self.ct_queries;
        clone.reached = self.reached;
        clone.all_leaves = self.all_leaves;
        clone.all_time = self.all_time;
        clone.all_depth = self.all_depth;
        clone.all_searches = self.all_searches;
        clone.base.frame_leaves = self.base.frame_leaves;
        clone.base.total_leaves = self.base.total_leaves;
        clone.base.frame_time = self.base.frame_time;
        clone.base.total_time = self.base.total_time;
        clone.fixed = true;
        clone
    }
}

impl PuppetAlgorithm for PuppetSearchAB {
    fn start_new_computation_state(&mut self, player: i32, gs: &GameState) -> Result<()> {
        self.start_new_computation(player, gs.clone());
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        PuppetSearchAB::compute_during_one_game_frame(self)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        PuppetSearchAB::get_best_action_so_far(self)
    }

    fn clone_puppet(&self) -> Box<dyn PuppetAlgorithm> {
        Box::new(self.clone_search())
    }

    fn plan_choices(&self) -> ChoiceCombination {
        PuppetSearchAB::plan_choices(self)
    }
}

impl AI for PuppetSearchAB {
    fn reset(&mut self) {
        self.base.reset();
        self.current_plan = AbPlan::new(None);
        self.stack.clear();
        self.head = None;
        self.last_finished_head = None;
        self.depth = 0;
        self.clear_stats();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        // Java asserts PLAN here, but assertions are disabled by default.
        if self.base.last_search_frame == -1 || self.stack.is_empty() {
            if self.debug >= 1 {
                println!(
                    "Restarting after {} frames, {} ms",
                    gs.get_time() - self.base.last_search_frame,
                    self.base
                        .last_search_time
                        .map(|start| start.elapsed().as_millis())
                        .unwrap_or(0)
                );
            }
            self.start_new_computation(player, gs.clone());
        }
        if self.debug >= 2 {
            println!(
                "Starting ABCD at frame {}, player {} with {} ms",
                gs.get_time(),
                player,
                self.base.time_budget
            );
        }
        if !self.stack.is_empty() {
            self.compute_during_one_game_frame()?;
        }
        if gs.can_execute_any_action(player) && gs.winner() == -1 {
            if self.debug >= 2 {
                println!(
                    "Issuing move using choices: {:?}",
                    self.current_plan.get_choices()
                );
            }
            self.current_plan
                .update(gs, self.max_player, self.base.step_playout_time);
            self.base.script.set_default_choices();
            let choices = self.current_plan.get_choices();
            self.base.script.set_choices(&choices);
            self.base.script.get_action(player, gs)
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_search())
    }

    fn name(&self) -> &'static str {
        "PuppetSearchAB"
    }

    fn statistics_string(&self) -> Option<String> {
        // Java divides by allSearches without a guard; after reset it starts at
        // -1 and the first search makes it 0, so statisticsString throws. Use "-"
        // instead of panicking (documented adaptation). The fixed variant starts
        // the counter at zero and reports zeroed averages until a search starts.
        if self.fixed && self.all_searches == 0 {
            return Some(
                "Average Number of Leaves: 0, Average Depth: 0, Average Time: 0".to_string(),
            );
        }
        if self.all_searches > 0 {
            Some(format!(
                "Average Number of Leaves: {}, Average Depth: {}, Average Time: {}",
                self.all_leaves / self.all_searches,
                self.all_depth / self.all_searches,
                self.all_time / self.all_searches
            ))
        } else {
            Some("Average Number of Leaves: -, Average Depth: -, Average Time: -".to_string())
        }
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new("TimeBudget", ParameterType::Int, ParameterValue::Int(100)),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlanTimeBudget",
                ParameterType::Int,
                ParameterValue::Int(5000),
            ),
            ParameterSpecification::new(
                "PlanIterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "StepPlayoutTime",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String(self.base.evaluation.name().to_string()),
            ),
        ]
    }
}

impl AIWithComputationBudget for PuppetSearchAB {
    fn time_budget(&self) -> i32 {
        self.base.time_budget
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.base.time_budget = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.base.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.base.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_search())
    }
}

impl InterruptibleAI for PuppetSearchAB {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        PuppetSearchAB::start_new_computation(self, player, gs);
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        PuppetSearchAB::compute_during_one_game_frame(self)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        PuppetSearchAB::get_best_action_so_far(self)
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_search())
    }
}

impl fmt::Display for PuppetSearchAB {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PuppetSearchAB({}, {}, {}, {}, {}, {}, {})",
            self.base.time_budget,
            self.base.iterations_budget,
            self.base.plan_time,
            self.base.plan_playouts,
            self.base.step_playout_time,
            self.base.script.name(),
            self.base.evaluation.name()
        )
    }
}

// ---------------------------------------------------------------------------
// PuppetMCTSNode and PuppetSearchMCTS
// ---------------------------------------------------------------------------

type MctsNodeRef = Rc<RefCell<PuppetMCTSNode>>;

/// Java's `PuppetMCTSNode`.
pub struct PuppetMCTSNode {
    gs: Rc<GameState>,
    c: f32,
    parent: Option<Weak<RefCell<PuppetMCTSNode>>>,
    script: Rc<dyn ConfigurableScript>,
    evaluation_bound: f32,

    children: Vec<MctsNodeRef>,
    prev_move: Option<Move>,
    next_player_in_simultaneous_node: i32,

    actions: Vec<Move>,
    visit_count: Vec<i32>,
    accum_evaluation: Vec<f32>,
    total_visit_count: i32,
    index: i32,
}

impl PuppetMCTSNode {
    /// Java's root constructor. Kept public because `PuppetMCTSNode` is public in
    /// Java too; the search uses it through `PuppetSearchMCTS`.
    pub fn new(
        gs: GameState,
        script: Box<dyn ConfigurableScript>,
        c: f32,
        next_player_in_simultaneous_node: i32,
        bound: f32,
    ) -> Self {
        Self::with_parent(
            Rc::new(gs),
            Rc::from(script),
            c,
            next_player_in_simultaneous_node,
            bound,
            None,
            None,
            -1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_parent(
        gs: Rc<GameState>,
        script: Rc<dyn ConfigurableScript>,
        c: f32,
        next_player_in_simultaneous_node: i32,
        evaluation_bound: f32,
        parent: Option<Weak<RefCell<PuppetMCTSNode>>>,
        prev_move: Option<Move>,
        index: i32,
    ) -> Self {
        let to_move = match &prev_move {
            Some(prev) => 1 - prev.player,
            None => next_player_in_simultaneous_node,
        };
        let combinations = script.get_choice_combinations(to_move, &gs);
        let actions: Vec<Move> = combinations
            .into_iter()
            .map(|choices| Move::new(choices, to_move))
            .collect();
        let action_count = actions.len();
        Self {
            gs,
            c,
            parent,
            script,
            evaluation_bound,
            children: Vec::new(),
            prev_move,
            next_player_in_simultaneous_node,
            actions,
            visit_count: vec![0; action_count],
            accum_evaluation: vec![0.0; action_count],
            total_visit_count: 0,
            index,
        }
    }

    fn best_child(&self) -> Option<MctsNodeRef> {
        if self.children.is_empty() {
            return None;
        }
        let mut best = -1i32;
        let mut best_visit_count = 0;
        for (child, value) in self.visit_count.iter().enumerate() {
            if best == -1 || *value > best_visit_count {
                best = child as i32;
                best_visit_count = *value;
            }
        }
        Some(Rc::clone(&self.children[best as usize]))
    }

    /// Java's `selectLeaf`. The receiver is an `Rc<RefCell<...>>` so children can
    /// be expanded and traversed recursively, exactly like Java object identity.
    fn select_leaf(this: &MctsNodeRef, step: i32, fixed: bool) -> Result<MctsNodeRef> {
        let (child_count, action_count) = {
            let node = this.borrow();
            (node.children.len(), node.actions.len())
        };

        if child_count < action_count {
            let (prev_move_is_none, move_) = {
                let node = this.borrow();
                (node.prev_move.is_none(), node.actions[child_count].clone())
            };
            if prev_move_is_none {
                // first player
                let (gs, script, c, next_player, bound) = {
                    let node = this.borrow();
                    (
                        Rc::clone(&node.gs),
                        Rc::clone(&node.script),
                        node.c,
                        node.next_player_in_simultaneous_node,
                        node.evaluation_bound,
                    )
                };
                let child = Self::with_parent(
                    gs,
                    script,
                    c,
                    1 - next_player,
                    bound,
                    Some(Rc::downgrade(this)),
                    Some(move_),
                    child_count as i32,
                );
                let child = Rc::new(RefCell::new(child));
                this.borrow_mut().children.push(Rc::clone(&child));
                Self::select_leaf(&child, step, fixed)
            } else {
                // second player
                if this.borrow().gs.gameover() {
                    return Ok(Rc::clone(this));
                }
                let (gs, script, c, next_player, bound, prev_move) = {
                    let node = this.borrow();
                    (
                        Rc::clone(&node.gs),
                        Rc::clone(&node.script),
                        node.c,
                        node.next_player_in_simultaneous_node,
                        node.evaluation_bound,
                        node.prev_move
                            .clone()
                            .expect("second-side node has prev move"),
                    )
                };
                let mut gs2 = (*gs).clone();
                let mut sc1 = script.clone_script();
                sc1.reset();
                let mut sc2 = script.clone_script();
                sc2.reset();
                sc1.set_choices(&prev_move.choices);
                sc2.set_choices(&move_.choices);
                simulate(
                    &mut gs2,
                    |p, g| sc1.get_action(p, g),
                    |p, g| sc2.get_action(p, g),
                    prev_move.player,
                    move_.player,
                    step,
                )?;
                // Same Java quirk as ABCD: the next simultaneous node keeps
                // `next_player_in_simultaneous_node`, it is not flipped here.
                // The fixed search advances to the other player.
                let child_next_player = next_after_second_move(fixed, next_player);
                let child = Self::with_parent(
                    Rc::new(gs2),
                    script,
                    c,
                    child_next_player,
                    bound,
                    Some(Rc::downgrade(this)),
                    None,
                    child_count as i32,
                );
                let child = Rc::new(RefCell::new(child));
                this.borrow_mut().children.push(Rc::clone(&child));
                Ok(child)
            }
        } else {
            // all children expanded, bandit policy:
            let mut best_score = 0.0f64;
            let mut best = -1i32;
            {
                let node = this.borrow();
                for child in 0..node.children.len() {
                    let visits = node.visit_count[child] as f64;
                    let mut exploitation = (node.accum_evaluation[child] as f64) / visits;
                    exploitation /= node.evaluation_bound as f64;
                    let exploration = ((node.total_visit_count as f64).ln() / visits).sqrt();
                    let tmp = exploitation + (node.c as f64) * exploration;
                    if best == -1 || tmp > best_score {
                        best = child as i32;
                        best_score = tmp;
                    }
                }
            }
            if best == -1 {
                Ok(Rc::clone(this))
            } else {
                let child = Rc::clone(&this.borrow().children[best as usize]);
                Self::select_leaf(&child, step, fixed)
            }
        }
    }

    /// Independent copy of a search subtree for the corrected clone. Parent
    /// links are rebuilt so the clone and the original cannot mutate each
    /// other's statistics.
    fn clone_tree(this: &MctsNodeRef) -> MctsNodeRef {
        let cloned = Rc::new(RefCell::new({
            let node = this.borrow();
            Self {
                gs: Rc::clone(&node.gs),
                c: node.c,
                parent: None,
                script: Rc::clone(&node.script),
                evaluation_bound: node.evaluation_bound,
                children: Vec::with_capacity(node.children.len()),
                prev_move: node.prev_move.clone(),
                next_player_in_simultaneous_node: node.next_player_in_simultaneous_node,
                actions: node.actions.clone(),
                visit_count: node.visit_count.clone(),
                accum_evaluation: node.accum_evaluation.clone(),
                total_visit_count: node.total_visit_count,
                index: node.index,
            }
        }));
        let children = this.borrow().children.clone();
        for child in children {
            let child_clone = Self::clone_tree(&child);
            child_clone.borrow_mut().parent = Some(Rc::downgrade(&cloned));
            cloned.borrow_mut().children.push(child_clone);
        }
        cloned
    }

    fn update(&mut self, evaluation: f32, player: i32) {
        self.total_visit_count += 1;
        let Some(parent) = self.parent.as_ref().and_then(Weak::upgrade) else {
            return;
        };
        let node_player = self.player();
        {
            let mut parent_node = parent.borrow_mut();
            let index = self.index as usize;
            parent_node.accum_evaluation[index] += if node_player == player {
                evaluation
            } else {
                -evaluation
            };
            parent_node.visit_count[index] += 1;
        }
        parent.borrow_mut().update(evaluation, player);
    }

    fn player(&self) -> i32 {
        if let Some(parent) = self.parent.as_ref().and_then(Weak::upgrade) {
            let parent_node = parent.borrow();
            parent_node.actions[self.index as usize].player
        } else {
            -1
        }
    }

    /// Java's `leaf.parent.player()`. Returns `-1` if there is no parent (Java
    /// would NPE on a root leaf; choices are never empty in practice).
    fn parent_player(&self) -> i32 {
        if let Some(parent) = self.parent.as_ref().and_then(Weak::upgrade) {
            parent.borrow().player()
        } else {
            -1
        }
    }

    fn score(&self) -> f32 {
        if let Some(parent) = self.parent.as_ref().and_then(Weak::upgrade) {
            let parent_node = parent.borrow();
            let index = self.index as usize;
            debug_assert_eq!(parent_node.visit_count[index], self.total_visit_count);
            parent_node.accum_evaluation[index] / self.total_visit_count as f32
        } else {
            0.0
        }
    }

    fn to_string_with(&self, script: &dyn ConfigurableScript) -> String {
        let Some(best) = self.best_child() else {
            return String::new();
        };
        let (index, score, tail) = {
            let best_node = best.borrow();
            (
                best_node.index as usize,
                best_node.score(),
                best_node.to_string_with(script),
            )
        };
        format!(
            " time:{} {}, score: {}\n{}",
            self.gs.get_time(),
            self.actions[index].to_string_with(script),
            score,
            tail
        )
    }
}

impl fmt::Display for PuppetMCTSNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PuppetMCTSNode({}, actions: {})",
            self.gs.get_time(),
            self.actions.len()
        )
    }
}

#[derive(Clone)]
struct MctsPlan {
    node: Option<MctsNodeRef>,
}

impl MctsPlan {
    fn new(node: Option<MctsNodeRef>) -> Self {
        Self { node }
    }

    fn deep_clone(&self) -> Self {
        Self::new(self.node.as_ref().map(PuppetMCTSNode::clone_tree))
    }

    fn update(&mut self, gs: &GameState, player: i32, step_playout_time: i32) {
        while let Some(node) = self.node.clone() {
            let best = node.borrow().best_child();
            let Some(best) = best else {
                break;
            };
            let (time, best_player) = {
                let best_node = best.borrow();
                (node.borrow().gs.get_time(), best_node.player())
            };
            if (gs.get_time() - time) > step_playout_time || best_player != player {
                self.node = Some(best);
            } else {
                break;
            }
        }
    }

    fn get_choices(&self) -> ChoiceCombination {
        if !self.valid() {
            return Vec::new();
        }
        let Some(node) = &self.node else {
            return Vec::new();
        };
        let Some(best) = node.borrow().best_child() else {
            return Vec::new();
        };
        let index = best.borrow().index as usize;
        node.borrow().actions[index].choices.clone()
    }

    fn valid(&self) -> bool {
        self.node
            .as_ref()
            .is_some_and(|node| node.borrow().best_child().is_some())
    }

    fn to_string_with(&self, script: &dyn ConfigurableScript) -> String {
        // Java's Plan.toString() dereferences `node` without a null check; an
        // empty plan NPEs there. Returning an empty string is the safe analogue.
        self.node
            .as_ref()
            .map(|node| node.borrow().to_string_with(script))
            .unwrap_or_default()
    }
}

/// Java's `PuppetSearchMCTS`.
pub struct PuppetSearchMCTS {
    base: PuppetBase,
    debug: i32,
    eval_playout_time: i32,
    policy1: Box<dyn AI>,
    policy2: Box<dyn AI>,
    root: Option<MctsNodeRef>,
    current_plan: MctsPlan,
    c: f32,
    /// Opt into the `PuppetSearchMCTSFixed` corrections.
    fixed: bool,

    all_leaves: i64,
    all_time: i64,
    all_searches: i64,
}

impl PuppetSearchMCTS {
    /// The Rust registry requires `new(i32)`. Java's MCTS constructor takes a
    /// `UnitTypeTable`; `iterations` is read as the per-frame playout budget
    /// (`ITERATIONS_BUDGET`), matching the old Rust constructor's meaning, and
    /// the default unit type table is used for the default script.
    pub fn new(iterations: i32) -> Self {
        Self::with_utt(&UnitTypeTable::default(), iterations)
    }

    pub fn with_utt(utt: &UnitTypeTable, iterations: i32) -> Self {
        Self::with_parameters(
            100,
            iterations,
            5000,
            -1,
            100,
            100,
            Box::new(crate::ai::RandomBiasedAI::new(0)),
            Box::new(BasicConfigurableScript::new(utt)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        max_time_per_frame: i32,
        max_playouts_per_frame: i32,
        max_plan_time: i32,
        max_plan_playouts: i32,
        step_playout_time: i32,
        eval_playout_time: i32,
        policy: Box<dyn AI>,
        script: Box<dyn ConfigurableScript>,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        let policy1 = policy.clone_box();
        let policy2 = policy.clone_box();
        Self {
            base: PuppetBase::new(
                max_time_per_frame,
                max_playouts_per_frame,
                max_plan_time,
                max_plan_playouts,
                step_playout_time,
                script,
                evaluation,
            ),
            debug: 0,
            eval_playout_time,
            policy1,
            policy2,
            root: None,
            current_plan: MctsPlan::new(None),
            c: 0.0,
            fixed: false,
            all_leaves: 0,
            all_time: 0,
            all_searches: 0,
        }
    }

    pub fn debug(&self) -> i32 {
        self.debug
    }

    pub fn set_debug(&mut self, debug: i32) {
        self.debug = debug;
    }

    pub fn get_plan_time_budget(&self) -> i32 {
        self.base.get_plan_time_budget()
    }

    pub fn set_plan_time_budget(&mut self, value: i32) {
        self.base.set_plan_time_budget(value);
    }

    pub fn get_plan_iterations_budget(&self) -> i32 {
        self.base.get_plan_iterations_budget()
    }

    pub fn set_plan_iterations_budget(&mut self, value: i32) {
        self.base.set_plan_iterations_budget(value);
    }

    pub fn get_step_playout_time(&self) -> i32 {
        self.base.get_step_playout_time()
    }

    pub fn set_step_playout_time(&mut self, value: i32) {
        self.base.set_step_playout_time(value);
    }

    pub fn get_evaluation_function(&self) -> &dyn EvaluationFunction {
        self.base.evaluation.as_ref()
    }

    pub fn set_evaluation_function(&mut self, evaluation: Arc<dyn EvaluationFunction>) {
        self.base.evaluation = evaluation;
    }

    pub fn clear_stats(&mut self) {
        self.all_time = 0;
        self.all_leaves = 0;
        self.all_searches = if self.fixed { 0 } else { -1 };
    }

    pub fn get_eval_playout_time(&self) -> i32 {
        self.eval_playout_time
    }

    pub fn set_eval_playout_time(&mut self, value: i32) {
        self.eval_playout_time = value;
    }

    pub fn get_policy(&self) -> &dyn AI {
        self.policy1.as_ref()
    }

    pub fn set_policy(&mut self, policy: &dyn AI) {
        self.policy1 = policy.clone_box();
        self.policy2 = policy.clone_box();
    }

    fn set_c(&mut self, gs: &GameState) {
        let width = gs.pgs().width();
        self.c = if width <= 8 {
            1.0
        } else if width <= 16 {
            10.0
        } else {
            0.1
        };
    }

    fn search_done(&self) -> bool {
        self.base.plan && self.base.plan_budget_expired()
    }

    /// Java's `startNewComputation`.
    pub fn start_new_computation(&mut self, player: i32, gs: GameState) {
        self.set_c(&gs);
        self.base.last_search_frame = gs.get_time();
        self.base.last_search_time = Some(Instant::now());
        let script = self.base.script.clone_script();
        let bound = self.base.evaluation.upper_bound(&gs);
        let root = PuppetMCTSNode::new(gs, script, self.c, player, bound);
        self.root = Some(Rc::new(RefCell::new(root)));
        self.all_leaves += self.base.total_leaves;
        self.all_time += self.base.total_time;
        self.all_searches += 1;
        self.base.total_leaves = 0;
        self.base.total_time = 0;
    }

    /// Java's `getBestActionSoFar`.
    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        // Java asserts !PLAN, disabled by default.
        let root = self
            .root
            .as_ref()
            .ok_or_else(|| Error::Invalid("PuppetSearchMCTS has no root".to_string()))?;
        if self.debug >= 1 {
            println!(
                "Done. Moves:\n{} in {} ms, wall time: {} ms, playouts: {}",
                self.current_plan.to_string_with(self.base.script.as_ref()),
                self.base.total_time,
                self.base
                    .last_search_time
                    .map(|start| start.elapsed().as_millis())
                    .unwrap_or(0),
                self.base.total_leaves
            );
        }
        let root = root.borrow();
        let best = root
            .best_child()
            .ok_or_else(|| Error::Invalid("PuppetSearchMCTS root has no children".to_string()))?;
        let choices = root.actions[best.borrow().index as usize].choices.clone();
        let next_player = root.next_player_in_simultaneous_node;
        let gs = Rc::clone(&root.gs);
        drop(root);
        self.base.script.set_default_choices();
        self.base.script.set_choices(&choices);
        self.base.script.get_action(next_player, &gs)
    }

    /// Java's `computeDuringOneGameFrame`.
    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.base.frame_start_time = Instant::now();
        let mut prev = self.base.frame_start_time;
        self.base.frame_leaves = 0;
        if self.debug >= 2 {
            println!("Search...");
        }

        loop {
            self.monte_carlo_run()?;

            let next = Instant::now();
            self.base.total_time += (next - prev).as_millis() as i64;
            prev = next;
            self.base.frame_time = (next - self.base.frame_start_time).as_millis() as i64;

            if self.base.frame_budget_expired() || self.search_done() {
                break;
            }
        }

        if self.search_done() {
            self.current_plan = MctsPlan::new(self.root.take());
            if self.debug >= 1 {
                println!(
                    "Done. Updating Plan:\n{} in {} ms, wall time: {} ms, playouts: {}",
                    self.current_plan.to_string_with(self.base.script.as_ref()),
                    self.base.total_time,
                    self.base
                        .last_search_time
                        .map(|start| start.elapsed().as_millis())
                        .unwrap_or(0),
                    self.base.total_leaves
                );
            }
        }
        Ok(())
    }

    fn monte_carlo_run(&mut self) -> Result<()> {
        let Some(root) = &self.root else {
            return Ok(());
        };
        let leaf = PuppetMCTSNode::select_leaf(root, self.base.step_playout_time, self.fixed)?;
        let (gameover, leaf_player, parent_player, leaf_gs) = {
            let node = leaf.borrow();
            (
                node.gs.gameover(),
                node.player(),
                node.parent_player(),
                Rc::clone(&node.gs),
            )
        };

        let evaluation = if !gameover {
            self.base.frame_leaves += 1;
            self.base.total_leaves += 1;
            self.policy1.reset();
            self.policy2.reset();
            let mut gs2 = (*leaf_gs).clone();
            simulate(
                &mut gs2,
                |p, g| self.policy1.get_action(p, g),
                |p, g| self.policy2.get_action(p, g),
                parent_player,
                leaf_player,
                self.eval_playout_time,
            )?;
            self.base
                .evaluation
                .evaluate(leaf_player, 1 - leaf_player, &gs2)
        } else {
            self.base
                .evaluation
                .evaluate(leaf_player, 1 - leaf_player, &leaf_gs)
        };

        leaf.borrow_mut().update(evaluation, leaf_player);
        Ok(())
    }

    fn clone_search(&self) -> Self {
        // Java's clone is documented as broken as well: it copies the plan and
        // last search frame/time, but not the root or statistics. `C` is
        // recomputed on the next `getAction`.
        let mut clone = Self::with_parameters(
            self.base.time_budget,
            self.base.iterations_budget,
            self.base.plan_time,
            self.base.plan_playouts,
            self.base.step_playout_time,
            self.eval_playout_time,
            self.policy1.clone_box(),
            self.base.script.clone_script(),
            Arc::clone(&self.base.evaluation),
        );
        clone.base.last_search_frame = self.base.last_search_frame;
        clone.base.last_search_time = self.base.last_search_time;
        if !self.fixed {
            clone.current_plan = self.current_plan.clone();
            return clone;
        }

        clone.debug = self.debug;
        clone.c = self.c;
        clone.root = self.root.as_ref().map(PuppetMCTSNode::clone_tree);
        clone.current_plan = self.current_plan.deep_clone();
        clone.all_leaves = self.all_leaves;
        clone.all_time = self.all_time;
        clone.all_searches = self.all_searches;
        clone.base.frame_leaves = self.base.frame_leaves;
        clone.base.total_leaves = self.base.total_leaves;
        clone.base.frame_time = self.base.frame_time;
        clone.base.total_time = self.base.total_time;
        clone.fixed = true;
        clone
    }
}

impl PuppetAlgorithm for PuppetSearchMCTS {
    fn start_new_computation_state(&mut self, player: i32, gs: &GameState) -> Result<()> {
        self.start_new_computation(player, gs.clone());
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        PuppetSearchMCTS::compute_during_one_game_frame(self)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        PuppetSearchMCTS::get_best_action_so_far(self)
    }

    fn clone_puppet(&self) -> Box<dyn PuppetAlgorithm> {
        Box::new(self.clone_search())
    }

    fn plan_choices(&self) -> ChoiceCombination {
        self.current_plan.get_choices()
    }
}

impl AI for PuppetSearchMCTS {
    fn reset(&mut self) {
        self.base.reset();
        self.policy1.reset();
        self.policy2.reset();
        self.current_plan = MctsPlan::new(None);
        self.root = None;
        self.clear_stats();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        // Java asserts PLAN here, but assertions are disabled by default.
        self.set_c(gs);
        if self.base.last_search_frame == -1 || self.root.is_none() {
            if self.debug >= 1 {
                println!(
                    "Restarting after {} frames, {} ms ({} ms)",
                    gs.get_time() - self.base.last_search_frame,
                    self.base
                        .last_search_time
                        .map(|start| start.elapsed().as_millis())
                        .unwrap_or(0),
                    self.base.total_time
                );
            }
            self.start_new_computation(player, gs.clone());
        }
        if self.debug >= 3 {
            println!(
                "Starting MCTS at frame {}, player {} with {} ms",
                gs.get_time(),
                player,
                self.base.time_budget
            );
        }

        // Expand the tree.
        if self.root.is_some() {
            self.compute_during_one_game_frame()?;
        }

        // Execute the current plan.
        if gs.can_execute_any_action(player) && gs.winner() == -1 {
            self.current_plan
                .update(gs, player, self.base.step_playout_time);
            if self.debug >= 2 {
                println!(
                    "Issuing move using choices: {:?}",
                    self.current_plan.get_choices()
                );
            }
            self.base.script.set_default_choices();
            let choices = self.current_plan.get_choices();
            self.base.script.set_choices(&choices);
            self.base.script.get_action(player, gs)
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_search())
    }

    fn name(&self) -> &'static str {
        "PuppetSearchMCTS"
    }

    fn statistics_string(&self) -> Option<String> {
        // Java's allSearches is incremented from -1 after a reset, so the first
        // completed search still reports "-". Preserved in the faithful variant;
        // the fixed variant counters start at zero.
        if self.fixed && self.all_searches == 0 {
            return Some("Average Number of Leaves: 0, Average Time: 0".to_string());
        }
        if self.all_searches > 0 {
            Some(format!(
                "Average Number of Leaves: {}, Average Time: {}",
                self.all_leaves / self.all_searches,
                self.all_time / self.all_searches
            ))
        } else {
            Some("Average Number of Leaves: -, Average Time: -".to_string())
        }
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new("TimeBudget", ParameterType::Int, ParameterValue::Int(100)),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlanTimeBudget",
                ParameterType::Int,
                ParameterValue::Int(5000),
            ),
            ParameterSpecification::new(
                "PlanIterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "StepPlayoutTime",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new(
                "EvalPlayoutTime",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new(
                "Policy",
                ParameterType::Custom("AI"),
                ParameterValue::String(self.policy1.name().to_string()),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String(self.base.evaluation.name().to_string()),
            ),
        ]
    }
}

impl AIWithComputationBudget for PuppetSearchMCTS {
    fn time_budget(&self) -> i32 {
        self.base.time_budget
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.base.time_budget = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.base.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.base.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_search())
    }
}

impl InterruptibleAI for PuppetSearchMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        PuppetSearchMCTS::start_new_computation(self, player, gs);
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        PuppetSearchMCTS::compute_during_one_game_frame(self)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        PuppetSearchMCTS::get_best_action_so_far(self)
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_search())
    }
}

impl fmt::Display for PuppetSearchMCTS {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PuppetSearchMCTS({}, {}, {}, {}, {}, {}, {}, {})",
            self.base.time_budget,
            self.base.iterations_budget,
            self.base.plan_time,
            self.base.plan_playouts,
            self.base.step_playout_time,
            self.eval_playout_time,
            self.policy1.name(),
            self.base.script.name()
        )
    }
}

// ---------------------------------------------------------------------------
// Corrected controllers
// ---------------------------------------------------------------------------

/// Default script for the corrected controllers: [`BasicConfigurableScript`]
/// with a cache-free [`FloodFillPathFinder`]. The `*Fixed` constructors wrap it
/// in [`FixedChoicePointScript`] when the search is created.
fn fixed_basic_script(utt: &UnitTypeTable) -> Box<dyn ConfigurableScript> {
    Box::new(BasicConfigurableScript::with_path_finder(
        utt,
        Box::new(FloodFillPathFinder::default()),
    ))
}

/// Corrected [`PuppetSearchAB`].
///
/// Wraps the faithful search with the corrections documented in this module:
/// ordinal choice pairs, the simultaneous-node player fix, an independent
/// clone and guarded statistics. The default script uses the cache-free
/// [`FloodFillPathFinder`].
pub struct PuppetSearchABFixed {
    inner: PuppetSearchAB,
}

impl PuppetSearchABFixed {
    pub fn new(utt: &UnitTypeTable) -> Self {
        let evaluation = Arc::new(SimpleSqrtEvaluationFunction::number3());
        Self::with_budgets(100, -1, 5000, -1, 100, fixed_basic_script(utt), evaluation)
    }

    /// Builds a fixed search around `script`. The script's choice pairs are
    /// corrected automatically; a custom script that embeds its own pathfinder
    /// is responsible for avoiding Java's stale flood-fill cache. The default
    /// constructors use `fixed_basic_script`, which is cache-free.
    #[allow(clippy::too_many_arguments)]
    pub fn with_budgets(
        max_time_per_frame: i32,
        max_playouts_per_frame: i32,
        max_plan_time: i32,
        max_plan_playouts: i32,
        playout_time: i32,
        script: Box<dyn ConfigurableScript>,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        let script: Box<dyn ConfigurableScript> = Box::new(FixedChoicePointScript::new(script));
        let mut inner = PuppetSearchAB::with_budgets(
            max_time_per_frame,
            max_playouts_per_frame,
            max_plan_time,
            max_plan_playouts,
            playout_time,
            script,
            evaluation,
        );
        inner.fixed = true;
        Self { inner }
    }

    pub fn inner(&self) -> &PuppetSearchAB {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut PuppetSearchAB {
        &mut self.inner
    }

    pub fn plan_choices(&self) -> ChoiceCombination {
        self.inner.plan_choices()
    }

    pub fn clone_fixed(&self) -> Self {
        Self {
            inner: self.inner.clone_search(),
        }
    }
}

impl AI for PuppetSearchABFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_fixed())
    }

    fn name(&self) -> &'static str {
        "PuppetSearchABFixed"
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

impl AIWithComputationBudget for PuppetSearchABFixed {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget()
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }

    fn iterations_budget(&self) -> i32 {
        self.inner.iterations_budget()
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_fixed())
    }
}

impl InterruptibleAI for PuppetSearchABFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs);
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_fixed())
    }
}

impl PuppetAlgorithm for PuppetSearchABFixed {
    fn start_new_computation_state(&mut self, player: i32, gs: &GameState) -> Result<()> {
        PuppetAlgorithm::start_new_computation_state(&mut self.inner, player, gs)
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        PuppetAlgorithm::compute_during_one_game_frame(&mut self.inner)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        PuppetAlgorithm::get_best_action_so_far(&mut self.inner)
    }

    fn clone_puppet(&self) -> Box<dyn PuppetAlgorithm> {
        Box::new(self.clone_fixed())
    }

    fn plan_choices(&self) -> ChoiceCombination {
        self.inner.plan_choices()
    }
}

impl fmt::Display for PuppetSearchABFixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PuppetSearchABFixed({})", self.inner)
    }
}

/// Corrected [`PuppetNoPlan`]. The default search is [`PuppetSearchABFixed`]
/// with the same budgets as Java's `PuppetNoPlan`.
pub struct PuppetNoPlanFixed {
    inner: PuppetNoPlan,
}

impl PuppetNoPlanFixed {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_script(fixed_basic_script(utt))
    }

    pub fn with_script(script: Box<dyn ConfigurableScript>) -> Self {
        let evaluation = Arc::new(SimpleSqrtEvaluationFunction::number3());
        let puppet = PuppetSearchABFixed::with_budgets(100, -1, -1, -1, 100, script, evaluation);
        Self {
            inner: PuppetNoPlan::with_puppet(Box::new(puppet)),
        }
    }

    pub fn with_puppet(puppet: Box<dyn PuppetAlgorithm>) -> Self {
        Self {
            inner: PuppetNoPlan::with_puppet(puppet),
        }
    }

    pub fn inner(&self) -> &PuppetNoPlan {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut PuppetNoPlan {
        &mut self.inner
    }

    pub fn puppet(&self) -> &dyn PuppetAlgorithm {
        self.inner.puppet()
    }

    pub fn plan_choices(&self) -> ChoiceCombination {
        self.inner.plan_choices()
    }
}

impl AI for PuppetNoPlanFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: self.inner.clone_no_plan(),
        })
    }

    fn name(&self) -> &'static str {
        "PuppetNoPlanFixed"
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

impl AIWithComputationBudget for PuppetNoPlanFixed {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget()
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }

    fn iterations_budget(&self) -> i32 {
        self.inner.iterations_budget()
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            inner: self.inner.clone_no_plan(),
        })
    }
}

impl InterruptibleAI for PuppetNoPlanFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs)
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(Self {
            inner: self.inner.clone_no_plan(),
        })
    }
}

impl fmt::Display for PuppetNoPlanFixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PuppetNoPlanFixed({})", self.inner)
    }
}

/// Corrected [`PuppetSearchMCTS`]. Uses the fixed script, advances the player
/// after a simultaneous cycle, keeps an independent search-tree clone and
/// guards the statistics counter.
pub struct PuppetSearchMCTSFixed {
    inner: PuppetSearchMCTS,
}

impl PuppetSearchMCTSFixed {
    pub fn new(iterations: i32) -> Self {
        Self::with_utt(&UnitTypeTable::default(), iterations)
    }

    pub fn with_utt(utt: &UnitTypeTable, iterations: i32) -> Self {
        Self::with_parameters(
            100,
            iterations,
            5000,
            -1,
            100,
            100,
            Box::new(crate::ai::RandomBiasedAI::new(0)),
            fixed_basic_script(utt),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        max_time_per_frame: i32,
        max_playouts_per_frame: i32,
        max_plan_time: i32,
        max_plan_playouts: i32,
        step_playout_time: i32,
        eval_playout_time: i32,
        policy: Box<dyn AI>,
        script: Box<dyn ConfigurableScript>,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        let script: Box<dyn ConfigurableScript> = Box::new(FixedChoicePointScript::new(script));
        let mut inner = PuppetSearchMCTS::with_parameters(
            max_time_per_frame,
            max_playouts_per_frame,
            max_plan_time,
            max_plan_playouts,
            step_playout_time,
            eval_playout_time,
            policy,
            script,
            evaluation,
        );
        inner.fixed = true;
        Self { inner }
    }

    pub fn inner(&self) -> &PuppetSearchMCTS {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut PuppetSearchMCTS {
        &mut self.inner
    }

    pub fn plan_choices(&self) -> ChoiceCombination {
        PuppetAlgorithm::plan_choices(&self.inner)
    }

    pub fn clone_fixed(&self) -> Self {
        Self {
            inner: self.inner.clone_search(),
        }
    }
}

impl AI for PuppetSearchMCTSFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_fixed())
    }

    fn name(&self) -> &'static str {
        "PuppetSearchMCTSFixed"
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

impl AIWithComputationBudget for PuppetSearchMCTSFixed {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget()
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }

    fn iterations_budget(&self) -> i32 {
        self.inner.iterations_budget()
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_fixed())
    }
}

impl InterruptibleAI for PuppetSearchMCTSFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs);
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_fixed())
    }
}

impl PuppetAlgorithm for PuppetSearchMCTSFixed {
    fn start_new_computation_state(&mut self, player: i32, gs: &GameState) -> Result<()> {
        PuppetAlgorithm::start_new_computation_state(&mut self.inner, player, gs)
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        PuppetAlgorithm::compute_during_one_game_frame(&mut self.inner)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        PuppetAlgorithm::get_best_action_so_far(&mut self.inner)
    }

    fn clone_puppet(&self) -> Box<dyn PuppetAlgorithm> {
        Box::new(self.clone_fixed())
    }

    fn plan_choices(&self) -> ChoiceCombination {
        PuppetAlgorithm::plan_choices(&self.inner)
    }
}

impl fmt::Display for PuppetSearchMCTSFixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PuppetSearchMCTSFixed({})", self.inner)
    }
}

#[cfg(test)]
mod fixed_tests {
    use super::*;

    fn two_player_state() -> (GameState, UnitTypeTable) {
        let utt = UnitTypeTable::new(1, 1);
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 10)).unwrap();
        pgs.add_player(Player::new(1, 10)).unwrap();
        let worker = utt.index_of_name("Worker").unwrap();
        let hp = utt.unit_types[worker].hp;
        pgs.add_unit(Unit::new(0, worker, hp, 1, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(1, worker, hp, 6, 6, 0)).unwrap();
        (GameState::new(pgs, utt.clone()), utt)
    }

    #[test]
    fn mcts_second_move_advances_player_only_when_fixed() {
        let (gs, utt) = two_player_state();
        for (fixed, expected) in [(false, 1), (true, 0)] {
            let root = Rc::new(RefCell::new(PuppetMCTSNode::new(
                gs.clone(),
                Box::new(BasicConfigurableScript::new(&utt)),
                1.0,
                0,
                100.0,
            )));
            let leaf = PuppetMCTSNode::select_leaf(&root, 1, fixed).unwrap();
            assert_eq!(leaf.borrow().next_player_in_simultaneous_node, expected);
        }
    }

    #[test]
    fn faithful_flood_fill_cache_keeps_stale_distances() {
        let utt = UnitTypeTable::new(1, 1);
        let mut pgs = PhysicalGameState::new(5, 3);
        pgs.add_player(Player::new(0, 10)).unwrap();
        pgs.add_player(Player::new(1, 10)).unwrap();
        let worker = utt.index_of_name("Worker").unwrap();
        let resource = utt.index_of_name("Resource").unwrap();
        let worker_hp = utt.unit_types[worker].hp;
        let resource_hp = utt.unit_types[resource].hp;
        let start = Unit::new(0, worker, worker_hp, 0, 1, 0);
        pgs.add_unit(start.clone()).unwrap();
        for x in 1..=3 {
            pgs.add_unit(Unit::new(-1, resource, resource_hp, x, 0, 10))
                .unwrap();
            pgs.add_unit(Unit::new(-1, resource, resource_hp, x, 2, 10))
                .unwrap();
        }
        let mut gs = GameState::new(pgs, utt.clone());
        let target = 9; // position (4, 1) on a width-5 map

        let mut faithful = PuppetFloodFillPathFinder::default();
        let first = faithful.find_path_to_position_in_range(&start, target, 0, &gs, None);
        assert_eq!(first.expect("path").parameter, DIRECTION_RIGHT);

        // Block the corridor behind the first step. The cached action's
        // immediate cell is still free, so Java's validation accepts the stale
        // distance field.
        gs.pgs_mut()
            .add_unit(Unit::new(-1, resource, resource_hp, 2, 1, 10))
            .unwrap();
        let stale = faithful.find_path_to_position_in_range(&start, target, 0, &gs, None);
        assert_eq!(stale.expect("stale cached path").parameter, DIRECTION_RIGHT);

        let mut fresh = FloodFillPathFinder::default();
        assert!(fresh
            .find_path_to_position_in_range(&start, target, 0, &gs, None)
            .is_none());
    }
}
