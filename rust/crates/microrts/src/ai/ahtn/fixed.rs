//! Corrected AHTN controller (`AHTNAIFixed`).
//!
//! [`AHTNAI`] stays a faithful port of `ai.ahtn.AHTNAI`, including the Java
//! bugs. This module adds a separate controller that opts into the corrections
//! classified as **Bug** in `docs/ai/correctness/JAVA_QUIRK_CORRECTIONS.md`:
//!
//! * `can-produce` resolves its second parameter (`p2`) instead of looking up
//!   `p1` twice.
//! * `direction.firstMatch` binds a variable to the first direction (`up`),
//!   matching `all_matches[0]`; the faithful port returns no match for
//!   variables.
//! * `!wait` counts from the cycle when execution of an operator-only
//!   decomposition starts instead of trusting `updatedTermCycle == -1`.
//! * Leaf evaluation uses [`SimpleSqrtEvaluationFunction3Fixed`], which divides
//!   hit points in floating point before `sqrt`.
//!
//! Every other Java quirk is preserved: this controller shares the planner,
//! domain representation, playout policy and execution path with [`AHTNAI`].
//! It is registered as `AHTNAI` (implementation type `AHTNAIFixed`, scoped
//! alias `ai.fixed.ahtn.AHTNAIFixed`) and must not be added to the Java-exact
//! equivalence matrix.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::action::PlayerAction;
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction3Fixed};
use crate::ai::AI;
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;

use super::domain::MdRef;
use super::predefined;
use super::{Domain, AHTNAI};

/// Toggles for the corrections applied by [`AHTNAIFixed`].
///
/// [`AHTNFixes::default`] enables every fix. Use [`AHTNFixes::none`] to obtain
/// the faithful AHTN behavior from the fixed controller (useful for differential
/// tests); individual fields can then be enabled one at a time with struct
/// update syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AHTNFixes {
    /// `can-produce` looks up the producer in `p2` instead of `p1`.
    pub can_produce_parameters: bool,
    /// `direction.firstMatch` returns a `UP` binding for a variable instead of
    /// `null`.
    pub direction_first_match: bool,
    /// `!wait` uses the cycle when the operator started executing when
    /// `updatedTermCycle` is still `-1`.
    pub wait_operator_cycle: bool,
    /// Construct the controller with [`SimpleSqrtEvaluationFunction3Fixed`]
    /// instead of Java's integer-HP `SimpleSqrtEvaluationFunction3`.
    pub float_hit_point_evaluation: bool,
}

impl AHTNFixes {
    /// No corrections: the fixed controller reproduces the faithful AHTN
    /// behavior.
    pub const NONE: AHTNFixes = AHTNFixes {
        can_produce_parameters: false,
        direction_first_match: false,
        wait_operator_cycle: false,
        float_hit_point_evaluation: false,
    };

    /// All corrections requested by the AHTN audit.
    pub const ALL: AHTNFixes = AHTNFixes {
        can_produce_parameters: true,
        direction_first_match: true,
        wait_operator_cycle: true,
        float_hit_point_evaluation: true,
    };

    pub const fn none() -> Self {
        Self::NONE
    }

    pub const fn all() -> Self {
        Self::ALL
    }

    /// True when no correction is enabled.
    pub const fn is_empty(&self) -> bool {
        !self.can_produce_parameters
            && !self.direction_first_match
            && !self.wait_operator_cycle
            && !self.float_hit_point_evaluation
    }
}

impl Default for AHTNFixes {
    fn default() -> Self {
        Self::ALL
    }
}

fn default_domain_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(super::DEFAULT_DOMAIN_FILE)
}

/// Corrected `ai.ahtn.AHTNAI` controller.
///
/// Wraps a faithful [`AHTNAI`] instance and enables the requested corrections
/// only for the duration of each decision. The wrapper keeps the same Java
/// defaults (flexible single-target portfolio domain, 100 ms, -1 iterations,
/// 100-cycle playout lookahead) and the faithful `WorkerRush` playout policy.
pub struct AHTNAIFixed {
    inner: AHTNAI,
    fixes: AHTNFixes,
}

impl AHTNAIFixed {
    /// Default domain and all corrections.
    pub fn new(utt: UnitTypeTable) -> Result<Self> {
        Self::with_domain_and_fixes(utt, &default_domain_path(), AHTNFixes::ALL)
    }

    /// Default domain with an explicit correction set.
    pub fn with_fixes(utt: UnitTypeTable, fixes: AHTNFixes) -> Result<Self> {
        Self::with_domain_and_fixes(utt, &default_domain_path(), fixes)
    }

    /// Explicit domain and all corrections.
    pub fn with_domain(utt: UnitTypeTable, path: &Path) -> Result<Self> {
        Self::with_domain_and_fixes(utt, path, AHTNFixes::ALL)
    }

    /// Explicit domain and correction set.
    pub fn with_domain_and_fixes(
        utt: UnitTypeTable,
        path: &Path,
        fixes: AHTNFixes,
    ) -> Result<Self> {
        let mut inner = AHTNAI::with_domain(utt, path)?;
        if fixes.float_hit_point_evaluation {
            inner.set_evaluation_function(Arc::new(SimpleSqrtEvaluationFunction3Fixed::default()));
        }
        Ok(AHTNAIFixed { inner, fixes })
    }

    pub fn fixes(&self) -> AHTNFixes {
        self.fixes
    }

    pub fn domain(&self) -> &Domain {
        self.inner.domain()
    }

    pub fn domain_file_name(&self) -> &Path {
        self.inner.domain_file_name()
    }

    pub fn set_domain_file_name(&mut self, path: &Path) -> Result<()> {
        self.inner.set_domain_file_name(path)
    }

    pub fn time_budget(&self) -> i32 {
        self.inner.time_budget()
    }

    pub fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }

    pub fn iterations_budget(&self) -> i32 {
        self.inner.iterations_budget()
    }

    pub fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }

    pub fn get_playout_lookahead(&self) -> i32 {
        self.inner.get_playout_lookahead()
    }

    pub fn set_playout_lookahead(&mut self, lookahead: i32) {
        self.inner.set_playout_lookahead(lookahead);
    }

    pub fn get_evaluation_function(&self) -> &dyn EvaluationFunction {
        self.inner.get_evaluation_function()
    }

    /// Replaces the leaf evaluation. This does not update [`AHTNFixes`]: the
    /// caller-provided function wins over the construction-time default.
    pub fn set_evaluation_function(&mut self, evaluation_function: Arc<dyn EvaluationFunction>) {
        self.inner.set_evaluation_function(evaluation_function);
    }

    pub fn get_playout_ai(&self) -> &dyn AI {
        self.inner.get_playout_ai()
    }

    pub fn set_playout_ai(&mut self, playout_ai: Box<dyn AI>) {
        self.inner.set_playout_ai(playout_ai);
    }

    /// Number of operators in the plan selected by the most recent
    /// `get_action` call.
    pub fn planned_operators(&self) -> usize {
        self.inner.planned_operators()
    }

    pub fn actions_being_executed(&self) -> &[MdRef] {
        self.inner.actions_being_executed()
    }
}

impl AI for AHTNAIFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.inner.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        // The guard restores the previous thread-local correction set, so a
        // faithful AHTNAI running later on this thread is unaffected.
        let _guard = predefined::enter_fixes(self.fixes);
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(AHTNAIFixed {
            inner: self.inner.clone(),
            fixes: self.fixes,
        })
    }

    fn name(&self) -> &'static str {
        "AHTNAI"
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn get_parameters(&self) -> Vec<crate::ai::ParameterSpecification> {
        // Java AHTN exposes the same four parameters; the correction set is a
        // Rust-only construction option, not a Java parameter.
        self.inner.get_parameters()
    }
}
