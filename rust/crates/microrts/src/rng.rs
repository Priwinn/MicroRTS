//! Exact port of `java.util.Random`.
//!
//! The Java master uses three process-global random sources in the engine:
//! `UnitAction.r` (damage), `GameState.r` (random move conflict resolution) and
//! `PlayerActionGenerator.r` (randomized enumeration). Java seeds them from the
//! clock by default. For equivalence tests the seed is set explicitly.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const MULTIPLIER: u64 = 0x5DEECE66D;
const ADDEND: u64 = 0xB;
const MASK: u64 = (1u64 << 48) - 1;

/// A bit-for-bit port of `java.util.Random`.
#[derive(Debug, Clone)]
pub struct JavaRandom {
    seed: u64,
}

impl JavaRandom {
    pub fn new(seed: i64) -> Self {
        let mut r = JavaRandom { seed: 0 };
        r.set_seed(seed);
        r
    }

    /// Equivalent to `java.util.Random.setSeed(long)`.
    pub fn set_seed(&mut self, seed: i64) {
        self.seed = ((seed as u64) ^ MULTIPLIER) & MASK;
    }

    #[inline]
    fn next_bits(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND)) & MASK;
        (self.seed >> (48 - bits)) as i32
    }

    /// Equivalent to `Random.nextInt(bound)`.
    pub fn next_int(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        let bound = bound as i64;
        if (bound as u64).is_power_of_two() {
            // Power of two.
            return ((bound * self.next_bits(31) as i64) >> 31) as i32;
        }
        loop {
            let bits = self.next_bits(31) as i64;
            let val = bits % bound;
            if bits - val + (bound - 1) >= 0 {
                return val as i32;
            }
        }
    }

    pub fn next_bool(&mut self) -> bool {
        self.next_bits(1) != 0
    }

    pub fn next_double(&mut self) -> f64 {
        let high = (self.next_bits(26) as i64) << 27;
        let low = self.next_bits(27) as i64;
        ((high + low) as f64) / ((1u64 << 53) as f64)
    }

    /// Equivalent to `Random.nextFloat()`: the top 24 bits divided by 2^24.
    pub fn next_float(&mut self) -> f32 {
        self.next_bits(24) as f32 / (1u32 << 24) as f32
    }
}

/// Small Rust-native RNG for corrected (`*Fixed`) AI variants.
///
/// SplitMix64 is deliberately independent of `java.util.Random`; fixed variants
/// are allowed to use native randomness rather than reproducing Java RNG quirks.
#[derive(Debug, Clone)]
pub struct RustRng {
    state: u64,
}

impl RustRng {
    pub fn new(seed: i64) -> Self {
        Self {
            state: (seed as u64) ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_int(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        (self.next_u64() % bound as u64) as i32
    }
}

static SEED_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Entropy seed for unseeded faithful/fixed AIs.
pub fn entropy_seed() -> i64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let counter = SEED_COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    (nanos ^ counter.rotate_left(17) ^ std::process::id() as u64) as i64
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);
static NEXT_SLOT: AtomicU64 = AtomicU64::new(1);

/// Equivalent to Java's `Unit.next_ID` static counter.
#[inline]
pub fn next_unit_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Advances `Unit.next_ID` if `id >= next_ID`, exactly like the Java constructor.
#[inline]
pub fn ensure_next_unit_id(id: u64) {
    if id != u64::MAX {
        NEXT_ID.fetch_max(id + 1, Ordering::Relaxed);
    }
}

/// Read-only access for tests and diagnostics.
#[inline]
pub fn current_next_unit_id() -> u64 {
    NEXT_ID.load(Ordering::Relaxed)
}

/// Resets the process-global unit ID counter. Used by tests and harnesses so that
/// every run starts from the same state as a fresh JVM.
#[inline]
pub fn reset_next_unit_id(value: u64) {
    NEXT_ID.store(value, Ordering::SeqCst);
}

/// Allocates the stable internal identity used to emulate Java object identity.
#[inline]
pub fn next_unit_slot() -> u64 {
    NEXT_SLOT.fetch_add(1, Ordering::Relaxed)
}

// Engine randomness. Java keeps one static Random in each class; for
// compatibility we provide a single seed hook and use separate generators for
// damage and conflict resolution, matching the Java call sites.
static DAMAGE_RNG: Mutex<Option<JavaRandom>> = Mutex::new(None);
static CONFLICT_RNG: Mutex<Option<JavaRandom>> = Mutex::new(None);
static GENERATOR_RNG: Mutex<Option<JavaRandom>> = Mutex::new(None);

fn with_rng<T>(slot: &Mutex<Option<JavaRandom>>, f: impl FnOnce(&mut JavaRandom) -> T) -> T {
    let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
    if guard.is_none() {
        // Java uses `new Random()`, seeded from the clock. We use a fixed seed
        // unless the caller asked for another one, so the engine is deterministic
        // by default (the default rules never touch these generators anyway).
        *guard = Some(JavaRandom::new(0));
    }
    f(guard.as_mut().unwrap())
}

/// Random integer used by non-deterministic damage (`UnitAction.r.nextInt`).
pub fn damage_next_int(bound: i32) -> i32 {
    with_rng(&DAMAGE_RNG, |r| r.next_int(bound))
}

/// Random integer used by random move conflict resolution (`GameState.r.nextInt`).
pub fn conflict_next_int(bound: i32) -> i32 {
    with_rng(&CONFLICT_RNG, |r| r.next_int(bound))
}

pub fn set_damage_seed(seed: i64) {
    *DAMAGE_RNG.lock().unwrap_or_else(|p| p.into_inner()) = Some(JavaRandom::new(seed));
}

pub fn set_conflict_seed(seed: i64) {
    *CONFLICT_RNG.lock().unwrap_or_else(|p| p.into_inner()) = Some(JavaRandom::new(seed));
}

/// Random integer used by `PlayerActionGenerator.randomizeOrder` and
/// `getRandom`. Java uses a separate static `Random` there.
pub fn generator_next_int(bound: i32) -> i32 {
    with_rng(&GENERATOR_RNG, |r| r.next_int(bound))
}

pub fn set_generator_seed(seed: i64) {
    *GENERATOR_RNG.lock().unwrap_or_else(|p| p.into_inner()) = Some(JavaRandom::new(seed));
}

/// Returns a copy of the current generator RNG state. Used by callers that need
/// an independently seeded generator (for example each `RandomAI` instance).
pub fn generator_rng_copy() -> JavaRandom {
    with_rng(&GENERATOR_RNG, |r| r.clone())
}

/// Sets both engine seeds, as a test harness would after constructing a JVM.
pub fn set_engine_seeds(damage_seed: i64, conflict_seed: i64) {
    set_damage_seed(damage_seed);
    set_conflict_seed(conflict_seed);
}

pub fn set_all_seeds(seed: i64) {
    set_damage_seed(seed);
    set_conflict_seed(seed);
    set_generator_seed(seed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_random_known_sequence() {
        // Values produced by `new Random(42)` in Java 21.
        let mut r = JavaRandom::new(42);
        let got: Vec<i32> = (0..5).map(|_| r.next_int(100)).collect();
        assert_eq!(got, vec![30, 63, 48, 84, 70]);
    }

    #[test]
    fn java_random_power_of_two() {
        let mut a = JavaRandom::new(1);
        let mut b = JavaRandom::new(1);
        for _ in 0..100 {
            assert_eq!(a.next_int(2), b.next_int(2));
        }
    }
}
