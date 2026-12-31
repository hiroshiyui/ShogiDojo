//! The evaluation: file format, updating move by move, and all SIMD versions.

mod common;

use common::{Random, random_file};
use dojo_engine::nnue::features::{BONA_PIECES, FeatureSet, active};
use dojo_engine::nnue::{Backend, Evaluator, Network};
use dojo_engine::{Color, Position, legal_moves};

const SETS: [FeatureSet; 2] = [FeatureSet::Kp, FeatureSet::HalfKp];

fn positions() -> impl Iterator<Item = Position> {
    include_str!("legal_moves.txt").lines().map(|l| l.split('|').next().unwrap().parse().unwrap())
}

/// Play random games. Evaluating only now and then makes the evaluator catch
/// up over several moves; taking moves back makes it use old sums again.
#[test]
fn updated_scores_equal_fresh_ones() {
    for set in SETS {
        let network = Network::from_bytes(&random_file(set)).unwrap();
        let mut random = Random(7);
        let (mut compared, mut different) = (0, std::collections::HashSet::new());
        for _ in 0..40 {
            let mut position = Position::start();
            let mut evaluator = Evaluator::new(&network);
            let mut played = 0;
            for _ in 0..300 {
                if played > 0 && random.next().is_multiple_of(4) {
                    position.undo();
                    evaluator.undo();
                    played -= 1;
                } else if !position.in_check() && random.next().is_multiple_of(8) {
                    position.pass();
                    evaluator.pass();
                    played += 1;
                } else {
                    let moves = legal_moves(&position);
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[random.next() as usize % moves.len()];
                    evaluator.play(&position, mv);
                    position.play(mv);
                    played += 1;
                }
                if random.next().is_multiple_of(2) {
                    let score = evaluator.evaluate(&position);
                    assert_eq!(score, Evaluator::new(&network).evaluate(&position), "{position}");
                    compared += 1;
                    different.insert(score);
                }
            }
        }
        assert!(compared > 4000 && different.len() > 500, "{} scores", different.len());
    }
}

#[test]
fn all_simd_versions_agree() {
    for set in SETS {
        let mut network = Network::from_bytes(&random_file(set)).unwrap();
        let mut results = Vec::new();
        for backend in Backend::ALL {
            if !network.set_backend(backend) {
                continue;
            }
            let mut scores = Vec::new();
            for mut position in positions().take(300) {
                let mut evaluator = Evaluator::new(&network);
                scores.push(evaluator.evaluate(&position));
                for &mv in legal_moves(&position).iter().take(20) {
                    evaluator.play(&position, mv);
                    position.play(mv);
                    scores.push(evaluator.evaluate(&position));
                    position.undo();
                    evaluator.undo();
                }
            }
            results.push((backend, scores));
        }
        assert!(results.len() >= 2, "only the plain version was tested");
        for (backend, scores) in &results[1..] {
            assert!(scores == &results[0].1, "{backend:?} differs from the plain version");
        }
    }
}

/// The trained network at the repository root. ShogiDojo's
/// tests/nnue/test_shipped_network.py expects the same scores: update both
/// after replacing the file on purpose.
#[test]
fn shipped_network_scores_known_positions() {
    let network = Network::from_bytes(include_bytes!("../../nnue_kp256.nnue")).unwrap();
    for (sfen, score) in [
        ("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1", 82),
        ("l+B4k1l/6gs1/p1sg+bpnpp/4p1p2/3p3r1/1pp1R4/PP1P1PP1P/1SG4P1/LN2KGSNL b N2p 61", -633),
        ("6+bkl/+B5gs1/p4p1pp/3sP4/3n2p2/1P3P3/P3+p1PLP/R1G4P1/L3KG1NL w R2SN5Pgn 132", 548),
    ] {
        let position: Position = sfen.parse().unwrap();
        assert_eq!(Evaluator::new(&network).evaluate(&position), score, "{sfen}");
    }
}

#[test]
fn inputs_of_a_known_position() {
    // The same example as in ShogiDojo's tests/nnue/test_data_format.py.
    let position: Position = "4k4/9/8+p/9/9/2P6/9/9/4K4 b 2P 1".parse().unwrap();
    let inputs = |set, view| {
        let mut list = Vec::new();
        active(set, &position, view, |input| list.push(input));
        list.sort();
        list
    };
    let black = inputs(FeatureSet::Kp, Color::Black);
    assert_eq!(black.len(), 40);
    let pieces = [1, 2, 90 + 59, 738 + 81 + 2];
    assert_eq!(black[..34], [0; 34]); // pieces missing from the game
    assert_eq!(black[34..38], pieces);
    assert_eq!(black[38..], [BONA_PIECES + 44, BONA_PIECES + 81 + 36]);
    let white = inputs(FeatureSet::Kp, Color::White);
    assert_eq!(white[34..38], [20, 21, 90 + 81 + 21, 738 + 78]);
    let half = inputs(FeatureSet::HalfKp, Color::Black);
    assert_eq!(half.len(), 38);
    assert_eq!(half[34..], pieces.map(|p| 44 * BONA_PIECES + p));
}

#[test]
fn both_players_see_the_same_in_a_symmetric_position() {
    let network = Network::from_bytes(&random_file(FeatureSet::Kp)).unwrap();
    let start = Position::start();
    let turned: Position = start.to_string().replace(" b ", " w ").parse().unwrap();
    let score = |position| Evaluator::new(&network).evaluate(position);
    assert_eq!(score(&start), score(&turned));
}

#[test]
fn unusable_files_are_rejected() {
    let good = random_file(FeatureSet::Kp);
    assert_eq!(Network::from_bytes(&good).unwrap().feature_set(), FeatureSet::Kp);
    let changed = |index: usize| {
        let mut file = good.clone();
        file[index] ^= 1;
        file
    };
    let longer = [&good[..], &[0]].concat();
    for file in [&[][..], &good[..good.len() - 1], &longer, &changed(0), &changed(4), &changed(16)]
    {
        assert!(Network::from_bytes(file).is_err());
    }
}
