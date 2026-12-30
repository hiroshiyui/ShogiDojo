//! The match program, with our own engine on both sides.

#[allow(dead_code)]
mod common;

use dojo_engine::Position;
use dojo_engine::nnue::features::FeatureSet;
use std::process::Command;

#[test]
fn plays_a_match() {
    let name = format!("dojo_match_test_{}.bin", std::process::id());
    let network = std::env::temp_dir().join(name);
    std::fs::write(&network, common::random_file(FeatureSet::Kp)).unwrap();
    let engine = env!("CARGO_BIN_EXE_dojo_usi");
    let run = |file: &str| {
        Command::new(env!("CARGO_BIN_EXE_dojo_match"))
            .args(["--new", engine, "--old", engine, "--games", "4", "--jobs", "2"])
            .args(["--go", "nodes 50", "--option", "USI_Hash=1"])
            .args(["--option", &format!("EvalFile={file}")])
            .output()
            .unwrap()
    };
    let good = run(network.to_str().unwrap());
    let bad = run("/does/not/exist");
    std::fs::remove_file(&network).unwrap();
    let text = String::from_utf8(good.stdout).unwrap();
    // Equal engines without randomness: swapping colours gives the same game,
    // so each pair is a tie.
    assert!(text.contains("Final: 4 games, score 50.0%"), "{text}");
    assert!(!bad.status.success());
    assert!(String::from_utf8(bad.stderr).unwrap().contains("/does/not/exist"));
}

#[test]
fn openings_are_usable() {
    let mut seen = std::collections::HashSet::new();
    for line in include_str!("../tools/openings.txt").lines() {
        let position: Position = line.parse().unwrap();
        assert!(!position.in_check() && seen.insert(position.key()), "{line}");
    }
    assert_eq!(seen.len(), 1000);
}
