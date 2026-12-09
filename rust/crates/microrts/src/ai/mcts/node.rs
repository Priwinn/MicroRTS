//! Shared `ai.mcts.MCTSNode` fields and the arbitrary-precision action key used
//! by the naive MCTS family.

use crate::state::GameState;
use crate::PlayerAction;

/// Java's `ai.mcts.MCTSNode` fields shared by every concrete node.
///
/// `node_type` is Java's field named `type` (`0` max, `1` min, `-1` terminal).
/// `parent` and `children` are arena indices instead of object references.
pub struct MCTSNode {
    pub node_type: i32,
    pub parent: Option<usize>,
    pub gs: GameState,
    pub depth: i32,
    pub actions: Option<Vec<PlayerAction>>,
    pub children: Option<Vec<usize>>,
    pub accum_evaluation: f64,
    pub visit_count: i32,
    pub creation_id: i32,
    pub highest_children_creation_id: i32,
    pub best_child_so_far: i32,
}

impl MCTSNode {
    pub fn new(gs: GameState, node_type: i32, parent: Option<usize>, depth: i32) -> Self {
        Self {
            node_type,
            parent,
            gs,
            depth,
            actions: None,
            children: None,
            accum_evaluation: 0.0,
            visit_count: 0,
            creation_id: -1,
            highest_children_creation_id: -1,
            best_child_so_far: -1,
        }
    }

    pub fn average_evaluation(&self) -> f64 {
        // Java divides without a zero check; f64 division preserves NaN/inf.
        self.accum_evaluation / self.visit_count as f64
    }

    /// Zero-safe average used by the `*Fixed` selection paths.
    ///
    /// Java's `/` yields `NaN` (or `inf`) for a zero visit count. Comparisons
    /// with `NaN` are always false, so a selection loop that starts with such a
    /// child silently keeps it. The corrected paths use this helper and treat an
    /// unvisited child as an evaluation of `0.0` when the caller has no better
    /// prior.
    pub fn average_evaluation_or_zero(&self) -> f64 {
        if self.visit_count > 0 {
            self.accum_evaluation / self.visit_count as f64
        } else {
            0.0
        }
    }

    pub fn terminal(&self) -> bool {
        self.node_type == -1
    }
}

/// Minimal arbitrary-precision non-negative integer.
///
/// Java's `NaiveMCTSNode` combines per-unit action codes with `BigInteger`
/// multipliers so that the joint action key never overflows. Only addition and
/// multiplication by a small non-negative integer are needed here.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BigUint {
    /// Little-endian base-2^32 limbs, with no trailing zero limbs.
    limbs: Vec<u32>,
}

impl BigUint {
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub fn from_u64(value: u64) -> Self {
        let mut limbs = vec![value as u32, (value >> 32) as u32];
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        Self { limbs }
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn normalize(mut self) -> Self {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        self
    }

    pub fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u64;
        for i in 0..len {
            let a = *self.limbs.get(i).unwrap_or(&0) as u64;
            let b = *other.limbs.get(i).unwrap_or(&0) as u64;
            let sum = a + b + carry;
            out.push(sum as u32);
            carry = sum >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }.normalize()
    }

    pub fn mul_small(&self, multiplier: u32) -> Self {
        if multiplier == 0 || self.is_zero() {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0u64;
        for limb in &self.limbs {
            let product = *limb as u64 * multiplier as u64 + carry;
            out.push(product as u32);
            carry = product >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }.normalize()
    }

    /// In-place exact equivalent of `self = self.add(&multiplier.mul_small(factor))`.
    /// Avoids two temporary limb vectors in the MCTS joint-action sampling loop.
    pub fn add_product_assign(&mut self, multiplier: &Self, factor: u32) {
        if factor == 0 || multiplier.is_zero() {
            return;
        }
        let len = self.limbs.len().max(multiplier.limbs.len());
        let mut carry = 0u64;
        let mut i = 0;
        while i < len || carry != 0 {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u64;
            let b = multiplier
                .limbs
                .get(i)
                .map(|limb| *limb as u64 * factor as u64)
                .unwrap_or(0);
            let sum = a + b + carry;
            if i < self.limbs.len() {
                self.limbs[i] = sum as u32;
            } else {
                self.limbs.push(sum as u32);
            }
            carry = sum >> 32;
            i += 1;
        }
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }
}

impl std::fmt::Display for BigUint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        // Decimal conversion by repeated division; only used in diagnostics.
        let mut digits: Vec<u8> = Vec::new();
        let mut value = self.clone();
        while !value.is_zero() {
            let mut quotient = vec![0u32; value.limbs.len()];
            let mut remainder = 0u64;
            for i in (0..value.limbs.len()).rev() {
                let current = (remainder << 32) | value.limbs[i] as u64;
                quotient[i] = (current / 10) as u32;
                remainder = current % 10;
            }
            digits.push(remainder as u8);
            value = Self { limbs: quotient }.normalize();
        }
        for digit in digits.iter().rev() {
            write!(f, "{digit}")?;
        }
        Ok(())
    }
}
