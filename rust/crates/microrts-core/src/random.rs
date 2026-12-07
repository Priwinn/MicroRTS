//! A small reimplementation of `java.util.Random`'s 48-bit LCG.
//!
//! The simulation is fully deterministic under conflict policy 1 and unit type
//! table version 1/2, but the Java code uses `Random` for version 3 damage and
//! conflict policy 2. Exposing the same algorithm lets tests reproduce those
//! modes by seed.

#[derive(Clone, Debug)]
pub struct JavaRandom {
    seed: i64,
}

const MULTIPLIER: i64 = 0x5DEECE66D;
const ADDEND: i64 = 0xB;
const MASK: i64 = (1i64 << 48) - 1;

impl JavaRandom {
    /// Equivalent to `new java.util.Random(seed)`.
    pub fn new(seed: i64) -> Self {
        let mut random = Self { seed: 0 };
        random.set_seed(seed);
        random
    }

    pub fn set_seed(&mut self, seed: i64) {
        self.seed = (seed ^ MULTIPLIER) & MASK;
    }

    pub fn next_int(&mut self) -> i32 {
        self.next(32)
    }

    pub fn next_int_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        let r = self.next(31);
        let m = bound - 1;
        if bound & m == 0 {
            ((bound as i64 * r as i64) >> 31) as i32
        } else {
            let mut u = r;
            loop {
                let r = u % bound;
                if u - r + m >= 0 {
                    return r;
                }
                u = self.next(31);
            }
        }
    }

    pub fn next_bool(&mut self) -> bool {
        self.next(1) != 0
    }

    pub(crate) fn next(&mut self, bits: i32) -> i32 {
        self.seed = self.seed.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND) & MASK;
        (self.seed >> (48 - bits)) as i32
    }
}
