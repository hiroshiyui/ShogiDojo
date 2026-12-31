//! The search: mates, rules, limits, and the USI conversation.

#[allow(dead_code)]
mod common;

use dojo_engine::nnue::Network;
use dojo_engine::nnue::features::FeatureSet;
use dojo_engine::rules::can_declare_win;
use dojo_engine::search::policy::Policy;
use dojo_engine::search::simple_policy::SimplePolicy;
use dojo_engine::search::table::Table;
use dojo_engine::search::time::Budget;
use dojo_engine::search::{Decision, Limits, MATE, MATE_LIMIT, Profile, Report, search};
use dojo_engine::usi::Engine;
use dojo_engine::{Position, legal_moves};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn network() -> Network {
    Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap()
}

fn think(network: &Network, position: &Position, limits: Limits) -> (Decision, Report) {
    let stop = AtomicBool::new(false);
    search(position, network, &Table::new(1), limits, &stop, &mut |_| {})
}

const PROFILES: [Profile; 3] = [Profile::Dojo, Profile::Yaneuraou, Profile::Simple];

fn depth(depth: i32) -> Limits {
    Limits { depth: Some(depth), ..Limits::default() }
}

#[test]
fn finds_mate_in_one() {
    let position: Position = "4k4/9/4P4/9/9/9/9/9/4K4 b G 1".parse().unwrap();
    for profile in PROFILES {
        let (decision, report) = think(&network(), &position, Limits { profile, ..depth(3) });
        assert!(matches!(decision, Decision::Play(mv) if mv.to_string() == "G*5b"));
        assert_eq!(report.score, MATE - 1);
    }
}

/// Whenever the search claims a mate, playing its line must really end in one,
/// after exactly the promised number of moves.
#[test]
fn claimed_mates_are_real() {
    claimed_mates_are_real_with(Profile::Simple);
}

#[test]
fn claimed_mates_are_real_in_the_imitation() {
    claimed_mates_are_real_with(Profile::Yaneuraou);
}

fn claimed_mates_are_real_with(profile: Profile) {
    let network = network();
    let (mut wins, mut losses) = (0, 0);
    for line in include_str!("legal_moves.txt").lines().step_by(5) {
        let start: Position = line.split('|').next().unwrap().parse().unwrap();
        if can_declare_win(&start) || legal_moves(&start).is_empty() {
            continue;
        }
        let limits = Limits { depth: Some(3), nodes: Some(20_000), profile, ..Limits::default() };
        let (_, report) = think(&network, &start, limits);
        if report.score.abs() < MATE_LIMIT {
            continue;
        }
        let mut position = start.clone();
        for &mv in &report.line {
            assert!(legal_moves(&position).contains(&mv), "{start}: {mv}");
            position.play(mv);
        }
        assert_eq!(report.line.len() as i32, MATE - report.score.abs(), "{start}");
        let mate = position.in_check() && legal_moves(&position).is_empty();
        assert!(mate || can_declare_win(&position), "{start}");
        if report.score > 0 { wins += 1 } else { losses += 1 }
    }
    assert!(wins >= 5 && losses >= 1, "{wins} wins, {losses} losses");
}

/// Several cores must keep to the same rules and limits as one.
#[test]
fn several_cores_search_together() {
    let network = network();
    let mate: Position = "4k4/9/4P4/9/9/9/9/9/4K4 b G 1".parse().unwrap();
    let start = Position::start();
    for (threads, profile) in [(2, PROFILES[0]), (4, PROFILES[0]), (2, PROFILES[1])] {
        let depth = |moves| Limits { profile, ..depth(moves) };
        let (_, report) = think(&network, &mate, Limits { threads, ..depth(3) });
        assert_eq!(report.score, MATE - 1);
        assert_eq!(report.line[0].to_string(), "G*5b");

        let limit = 200_000;
        let limits = Limits { nodes: Some(limit), threads, profile, ..Limits::default() };
        let (decision, report) = think(&network, &start, limits);
        assert!(matches!(decision, Decision::Play(mv) if legal_moves(&start).contains(&mv)));
        // The cores compare their numbers only now and then.
        assert!((limit..limit + 50_000).contains(&report.nodes), "{} positions", report.nodes);

        let budget = Budget::fixed(Duration::from_millis(100));
        let begin = Instant::now();
        let time = Some(budget);
        think(&network, &start, Limits { time, threads, profile, ..Limits::default() });
        assert!(begin.elapsed() < Duration::from_millis(1000), "the helpers did not stop");
    }
}

/// One core must always give the same answer, or tests could not compare
/// searches.
#[test]
fn one_core_repeats_its_answer() {
    let network = network();
    for profile in PROFILES {
        let limits = Limits { nodes: Some(30_000), profile, ..Limits::default() };
        let answers = [0, 1, 1].map(|threads| {
            let (_, report) = think(&network, &Position::start(), Limits { threads, ..limits });
            (report.line, report.score, report.nodes)
        });
        assert_eq!(answers[0], answers[1]);
        assert_eq!(answers[1], answers[2]);
    }
}

/// Every number, at both ends of its range: the search must still give a legal
/// move.
#[test]
fn works_with_every_policy() {
    let network = network();
    let check = |name: &str, value: i32, limits: Limits| {
        for start in [Position::start(), "4k4/9/9/9/4R4/9/9/9/4K4 w r2b 1".parse().unwrap()] {
            let limits = Limits { nodes: Some(3_000), ..limits };
            let (decision, _) = think(&network, &start, limits);
            let Decision::Play(mv) = decision else { panic!("{name}={value}: {decision:?}") };
            assert!(legal_moves(&start).contains(&mv), "{name}={value}");
        }
    };
    for &(name, _, low, high) in Policy::ALL {
        for value in [low, high] {
            let policy = format!("{name}={value}").parse().unwrap();
            check(name, value, Limits { policy, ..Limits::default() });
        }
    }
    for &(name, _, low, high) in SimplePolicy::ALL {
        for value in [low, high] {
            let simple = format!("{name}={value}").parse().unwrap();
            check(name, value, Limits { profile: Profile::Simple, simple, ..Limits::default() });
        }
    }
}

/// Changing the numbers of one profile must not change the others.
#[test]
fn each_profile_has_its_own_numbers() {
    let network = network();
    let count = |profile, limits: Limits| {
        think(&network, &Position::start(), Limits { profile, ..limits }).1.nodes
    };
    let normal = depth(6);
    // Without skipping late moves, there is more to search.
    let policy = Policy { late_moves_base: 100, ..Policy::default() };
    let simple = SimplePolicy { skip_max_depth: 0, ..SimplePolicy::default() };
    let (dojo, first) = (Limits { policy, ..normal }, Limits { simple, ..normal });
    assert_ne!(count(Profile::Dojo, dojo), count(Profile::Dojo, normal));
    assert!(count(Profile::Simple, first) > count(Profile::Simple, normal));
    assert_eq!(count(Profile::Dojo, first), count(Profile::Dojo, normal));
    assert_eq!(count(Profile::Simple, dojo), count(Profile::Simple, normal));
    let both = Limits { policy, simple, ..normal };
    assert_eq!(count(Profile::Yaneuraou, both), count(Profile::Yaneuraou, normal));
}

#[test]
fn resigns_only_when_mated() {
    let mated: Position = "4k4/4G4/4P4/9/9/9/9/9/4K4 w - 1".parse().unwrap();
    assert_eq!(think(&network(), &mated, depth(3)).0, Decision::Resign);
}

#[test]
fn a_stopped_search_still_gives_a_legal_move() {
    let network = network();
    let position = Position::start();
    let limits = Limits { nodes: Some(1), ..Limits::default() };
    let stop = AtomicBool::new(true);
    for profile in PROFILES {
        for (limits, stop) in [(limits, &AtomicBool::new(false)), (Limits::default(), &stop)] {
            let limits = Limits { profile, ..limits };
            let table = Table::new(1);
            let (decision, _) = search(&position, &network, &table, limits, stop, &mut |_| {});
            let legal = legal_moves(&position);
            assert!(matches!(decision, Decision::Play(mv) if legal.contains(&mv)));
        }
    }
}

#[test]
fn keeps_to_the_time() {
    let budget = Budget::fixed(Duration::from_millis(200));
    let start = Instant::now();
    think(&network(), &Position::start(), Limits { time: Some(budget), ..Limits::default() });
    assert!(start.elapsed() < Duration::from_millis(400), "{:?}", start.elapsed());
}

/// Talk to the engine as an app does, through pipes.
#[test]
fn usi_conversation() {
    let name = format!("dojo_engine_test_{}.bin", std::process::id());
    let file = std::env::temp_dir().join(name);
    std::fs::write(&file, common::random_file(FeatureSet::Kp)).unwrap();
    let (commands, mut app_out) = std::io::pipe().unwrap();
    let (app_in, answers) = std::io::pipe().unwrap();
    let engine = std::thread::spawn(move || Engine::new(answers).run(BufReader::new(commands)));
    let mut lines = BufReader::new(app_in).lines().map(|line| line.unwrap());
    let mut send = |text: &str| writeln!(app_out, "{text}").unwrap();
    let mut wait_for = |start: &str| lines.find(|line| line.starts_with(start)).unwrap();

    send("usi");
    wait_for("usiok");
    send("setoption name EvalFile value /does/not/exist");
    send("isready");
    assert!(wait_for("info string error").contains("/does/not/exist"));
    send(&format!("setoption name EvalFile value {}", file.display()));
    send("setoption name USI_Hash value 1");
    send("isready");
    wait_for("readyok");
    send("usinewgame");
    send("position startpos moves 7g7f");
    send("go btime 0 wtime 0 byoyomi 300");
    let answer = wait_for("bestmove");
    let position = Position::from_usi("startpos moves 7g7f").unwrap();
    let legal: Vec<String> = legal_moves(&position).iter().map(|mv| mv.to_string()).collect();
    assert!(legal.contains(&answer["bestmove ".len()..].to_string()), "{answer}");

    send("setoption name Profile value strongest");
    assert!(wait_for("info string error").contains("Profile"));
    send("setoption name Profile value yaneuraou");
    send("isready");
    wait_for("readyok");
    send("go byoyomi 300");
    let answer = wait_for("bestmove");
    assert!(legal.contains(&answer["bestmove ".len()..].to_string()), "{answer}");

    // `infinite` waits for `stop`, even when the search has nothing to do.
    send("position sfen 4k4/4G4/4P4/9/9/9/9/9/4K4 w - 1");
    send("go infinite");
    send("stop");
    assert_eq!(wait_for("bestmove"), "bestmove resign");
    send("go mate 1000");
    assert_eq!(wait_for("checkmate"), "checkmate notimplemented");
    send("quit");
    engine.join().unwrap();
    std::fs::remove_file(&file).unwrap();
}
