//! Value types shared by the whole engine: unit types / type table, a bit-exact
//! reimplementation of `java.util.Random`, and the canonical FNV-1a hasher used
//! by the cross-language golden tests.

pub const EMPTY_TYPE_TABLE: i32 = -1;
pub const VERSION_ORIGINAL: i32 = 1;
pub const VERSION_ORIGINAL_FINETUNED: i32 = 2;
pub const VERSION_NON_DETERMINISTIC: i32 = 3;

pub const CANCEL_BOTH: i32 = 1;
pub const CANCEL_RANDOM: i32 = 2;
pub const CANCEL_ALTERNATING: i32 = 3;

/// Exact reproduction of `java.util.Random` (48-bit linear congruential generator).
/// Needed so golden scenarios that seed Java's RNGs are reproducible in Rust.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JavaRandom {
    seed: i64,
}

const MULTIPLIER: i64 = 0x5DEE_CE66_D;
const ADDEND: i64 = 0xB;
const SEED_MASK: i64 = (1i64 << 48) - 1;

impl JavaRandom {
    /// Equivalent to `new Random(seed)`, including the seed scrambling.
    pub fn new(seed: i64) -> Self {
        Self {
            seed: (seed ^ MULTIPLIER) & SEED_MASK,
        }
    }

    /// Equivalent to Java's protected `next(int bits)`.
    pub fn next(&mut self, bits: u32) -> i32 {
        debug_assert!((1..=48).contains(&bits));
        self.seed = self
            .seed
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(ADDEND)
            & SEED_MASK;
        (self.seed >> (48 - bits)) as i32
    }

    /// Equivalent to `nextInt()`.
    pub fn next_int(&mut self) -> i32 {
        self.next(32)
    }

    /// Equivalent to `nextInt(bound)`, including the power-of-two fast path and
    /// the rejection loop of Java 8+.
    pub fn next_int_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        if bound & -bound == bound {
            return ((bound as i64 * self.next(31) as i64) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let value = bits % bound;
            if bits - value + (bound - 1) >= 0 {
                return value;
            }
        }
    }
}

/// FNV-1a over bytes, with helpers that emit the exact same bytes as the Java
/// golden generator (`String.valueOf(long)` in decimal ASCII).
#[derive(Clone, Debug)]
pub struct Fnv64 {
    hash: u64,
}

impl Default for Fnv64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv64 {
    pub fn new() -> Self {
        Self {
            hash: 0xcbf2_9ce4_8422_2325,
        }
    }

    pub fn byte(&mut self, b: u8) {
        self.hash ^= b as u64;
        self.hash = self.hash.wrapping_mul(0x100_0000_01b3);
    }

    pub fn str(&mut self, s: &str) {
        for b in s.bytes() {
            self.byte(b);
        }
    }

    pub fn i64(&mut self, value: i64) {
        self.str(&value.to_string());
    }

    pub fn i32(&mut self, value: i32) {
        self.i64(value as i64);
    }

    pub fn usize(&mut self, value: usize) {
        self.i64(value as i64);
    }

    pub fn finish(self) -> u64 {
        self.hash
    }

    pub fn hex(self) -> String {
        format!("{:016x}", self.hash)
    }
}

/// Mirrors `rts.units.UnitType` on master. `produces`/`produced_by` hold type IDs
/// rather than Java object references; the IDs are table indices, which is what
/// the engine actually relies on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitType {
    pub id: usize,
    pub name: String,
    pub cost: i32,
    pub hp: i32,
    pub min_damage: i32,
    pub max_damage: i32,
    pub attack_range: i32,
    pub produce_time: i32,
    pub move_time: i32,
    pub attack_time: i32,
    pub harvest_time: i32,
    pub return_time: i32,
    pub harvest_amount: i32,
    pub sight_radius: i32,
    pub is_resource: bool,
    pub is_stockpile: bool,
    pub can_harvest: bool,
    pub can_move: bool,
    pub can_attack: bool,
    pub produces: Vec<usize>,
    pub produced_by: Vec<usize>,
}

impl UnitType {
    /// The field defaults of Java's `UnitType` before a table applies overrides.
    pub fn with_name(name: &str) -> Self {
        Self {
            id: 0,
            name: name.to_string(),
            cost: 1,
            hp: 1,
            min_damage: 1,
            max_damage: 1,
            attack_range: 1,
            produce_time: 10,
            move_time: 10,
            attack_time: 10,
            harvest_time: 10,
            return_time: 10,
            harvest_amount: 1,
            sight_radius: 4,
            is_resource: false,
            is_stockpile: false,
            can_harvest: false,
            can_move: true,
            can_attack: true,
            produces: Vec::new(),
            produced_by: Vec::new(),
        }
    }
}

/// Mirrors `rts.units.UnitTypeTable`; the seven default types are always ordered
/// Resource, Base, Barracks, Worker, Light, Heavy, Ranged (IDs 0..6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitTypeTable {
    pub unit_types: Vec<UnitType>,
    pub move_conflict_resolution_strategy: i32,
}

impl Default for UnitTypeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl UnitTypeTable {
    pub fn new() -> Self {
        Self::with_version(VERSION_ORIGINAL)
    }

    pub fn with_version(version: i32) -> Self {
        Self::with_version_and_policy(version, CANCEL_BOTH)
    }

    pub fn with_version_and_policy(version: i32, policy: i32) -> Self {
        let mut table = Self {
            unit_types: Vec::new(),
            move_conflict_resolution_strategy: policy,
        };
        if version == EMPTY_TYPE_TABLE {
            return table;
        }
        table.build_defaults(version);
        table
    }

    fn add(&mut self, mut unit_type: UnitType) {
        unit_type.id = self.unit_types.len();
        self.unit_types.push(unit_type);
    }

    fn build_defaults(&mut self, version: i32) {
        // Resource
        let mut resource = UnitType::with_name("Resource");
        resource.is_resource = true;
        resource.can_move = false;
        resource.can_attack = false;
        resource.sight_radius = 0;
        self.add(resource);

        // Base
        let mut base = UnitType::with_name("Base");
        base.cost = 10;
        base.hp = 10;
        base.produce_time = match version {
            VERSION_ORIGINAL => 250,
            VERSION_ORIGINAL_FINETUNED => 200,
            // v3 keeps the class default of 10.
            _ => 10,
        };
        base.is_stockpile = true;
        base.can_move = false;
        base.can_attack = false;
        base.sight_radius = 5;
        self.add(base);

        // Barracks
        let mut barracks = UnitType::with_name("Barracks");
        barracks.cost = 5;
        barracks.hp = 4;
        barracks.produce_time = if version == VERSION_ORIGINAL { 200 } else { 100 };
        barracks.can_move = false;
        barracks.can_attack = false;
        barracks.sight_radius = 3;
        self.add(barracks);

        // Worker
        let mut worker = UnitType::with_name("Worker");
        worker.cost = 1;
        worker.hp = 1;
        if version == VERSION_NON_DETERMINISTIC {
            worker.min_damage = 0;
            worker.max_damage = 2;
        }
        worker.attack_range = 1;
        worker.produce_time = 50;
        worker.move_time = 10;
        worker.attack_time = 5;
        worker.harvest_time = 20;
        worker.return_time = 10;
        worker.can_harvest = true;
        worker.sight_radius = 3;
        self.add(worker);

        // Light
        let mut light = UnitType::with_name("Light");
        light.cost = 2;
        light.hp = 4;
        if version == VERSION_NON_DETERMINISTIC {
            light.min_damage = 1;
            light.max_damage = 3;
        } else {
            light.min_damage = 2;
            light.max_damage = 2;
        }
        light.attack_range = 1;
        light.produce_time = 80;
        light.move_time = 8;
        light.attack_time = 5;
        light.sight_radius = 2;
        self.add(light);

        // Heavy
        let mut heavy = UnitType::with_name("Heavy");
        if version == VERSION_NON_DETERMINISTIC {
            heavy.min_damage = 0;
            heavy.max_damage = 6;
            heavy.move_time = 10;
            heavy.hp = 8;
            heavy.cost = 3;
        } else {
            heavy.min_damage = 4;
            heavy.max_damage = 4;
            if version == VERSION_ORIGINAL {
                heavy.move_time = 12;
                heavy.hp = 4;
                heavy.cost = 2;
            } else {
                heavy.move_time = 10;
                heavy.hp = 8;
                heavy.cost = 3;
            }
        }
        heavy.attack_range = 1;
        heavy.produce_time = 120;
        heavy.attack_time = 5;
        heavy.sight_radius = 2;
        self.add(heavy);

        // Ranged
        let mut ranged = UnitType::with_name("Ranged");
        ranged.cost = 2;
        ranged.hp = 1;
        if version == VERSION_NON_DETERMINISTIC {
            ranged.min_damage = 1;
            ranged.max_damage = 2;
        }
        ranged.attack_range = 3;
        ranged.produce_time = 100;
        ranged.move_time = 10;
        ranged.attack_time = 5;
        ranged.sight_radius = 3;
        self.add(ranged);

        // Production graph (bidirectional, as in UnitType.produces).
        self.link(1, 3); // Base -> Worker
        self.link(2, 4); // Barracks -> Light
        self.link(2, 5); // Barracks -> Heavy
        self.link(2, 6); // Barracks -> Ranged
        self.link(3, 1); // Worker -> Base
        self.link(3, 2); // Worker -> Barracks
    }

    fn link(&mut self, producer: usize, produced: usize) {
        self.unit_types[producer].produces.push(produced);
        self.unit_types[produced].produced_by.push(producer);
    }

    pub fn type_by_name(&self, name: &str) -> Option<usize> {
        self.unit_types.iter().position(|ut| ut.name == name)
    }

    pub fn type_by_name_or_panic(&self, name: &str) -> usize {
        self.type_by_name(name)
            .unwrap_or_else(|| panic!("unknown unit type: {name}"))
    }

    pub fn max_attack_range(&self) -> i32 {
        self.unit_types
            .iter()
            .map(|ut| ut.attack_range)
            .max()
            .unwrap_or(0)
    }
}
