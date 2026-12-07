//! Differential test for the `java.util.Random` reimplementation.
//!
//! `tools/reference/RandomDump.java` prints the exact sequences produced by the
//! JDK for several seeds; the Rust LCG must match bit-for-bit.

use microrts_core::JavaRandom;
use std::path::PathBuf;

fn parse_i64_list(text: &str) -> Vec<i64> {
    text.split_whitespace()
        .map(|value| value.parse().unwrap())
        .collect()
}

#[test]
fn java_random_sequences_match_the_jdk() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/random.txt");
    let text = std::fs::read_to_string(&path).unwrap();
    let text = text.trim_start_matches('\u{feff}');
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let mut index = 0usize;
    let mut checked = 0usize;

    while index < lines.len() {
        let mut parts = lines[index].split_whitespace();
        assert_eq!(parts.next(), Some("SEED"));
        let seed: i64 = parts.next().unwrap().parse().unwrap();
        index += 1;
        let mut random = JavaRandom::new(seed);

        let mut expected_lines = 0;
        while index < lines.len() && lines[index] != "END" {
            let mut parts = lines[index].split_whitespace();
            let tag = parts.next().unwrap();
            let expected = parse_i64_list(&lines[index][tag.len()..]);
            let actual: Vec<i64> = match tag {
                "INT" => (0..expected.len())
                    .map(|_| random.next_int() as i64)
                    .collect(),
                "BOUND2" => (0..expected.len())
                    .map(|_| random.next_int_bound(2) as i64)
                    .collect(),
                "BOUND7" => (0..expected.len())
                    .map(|_| random.next_int_bound(7) as i64)
                    .collect(),
                "BOUND1000" => (0..expected.len())
                    .map(|_| random.next_int_bound(1000) as i64)
                    .collect(),
                other => panic!("unknown fixture tag {other}"),
            };
            assert_eq!(actual, expected, "seed {seed}: {tag}");
            index += 1;
            expected_lines += 1;
        }
        assert_eq!(expected_lines, 4, "seed {seed}: expected four sequences");
        assert_eq!(lines[index], "END");
        index += 1;
        checked += 1;
    }

    assert_eq!(checked, 5, "expected five seeds");
}
