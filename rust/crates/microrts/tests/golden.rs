mod support;

use std::path::Path;

fn repo(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(path)
        .to_string_lossy()
        .to_string()
}

fn golden(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn check_case(
    name: &str,
    map: &str,
    version: i32,
    crs: i32,
    seed: i64,
    cycles: i32,
    interval: i32,
) {
    let expected =
        std::fs::read_to_string(golden(name)).unwrap_or_else(|e| panic!("golden {name}: {e}"));
    let actual = support::run_policy(&repo(map), version, crs, seed, cycles, interval);
    let expected: Vec<&str> = expected.lines().collect();
    let max = expected.len().max(actual.len());
    for i in 0..max {
        let e = expected.get(i).copied();
        let a = actual.get(i).map(|s| s.as_str());
        if e != a {
            let start = i.saturating_sub(8);
            let mut context = String::new();
            for j in start..(i + 8).min(max) {
                context.push_str(&format!(
                    "  line {j}:\n    java: {:?}\n    rust: {:?}\n",
                    expected.get(j),
                    actual.get(j)
                ));
            }
            panic!(
                "golden mismatch for {name} at line {i}\n expected {e:?}\n actual   {a:?}\n{context}"
            );
        }
    }
}

#[test]
fn java_golden_simulations() {
    check_case(
        "basesWorkers8x8_v1_crs1.txt",
        "maps/8x8/basesWorkers8x8.xml",
        1,
        1,
        12345,
        500,
        100,
    );
    check_case(
        "melee8x8Mixed6_v1_crs3.txt",
        "maps/8x8/melee8x8Mixed6.xml",
        1,
        3,
        987654,
        800,
        100,
    );
    check_case(
        "BWDistantResources32x32_v3_crs2.txt",
        "maps/BWDistantResources32x32.xml",
        3,
        2,
        424242,
        500,
        100,
    );
    check_case(
        "GardenOfWar64x64_v2_crs2.txt",
        "maps/GardenOfWar64x64.xml",
        2,
        2,
        2024,
        300,
        100,
    );
}
