//! The move generator against known counts and against python-shogi.

use dojo_engine::movegen::{self, legal_captures, legal_quiets};
use dojo_engine::{Color, Kind, Move, Position, Square, legal_moves, perft};

fn position(text: &str) -> Position {
    Position::from_usi(text).unwrap()
}

fn is_legal(sfen: &str, mv: &str) -> bool {
    position(&format!("sfen {sfen}")).parse_move(mv).is_ok()
}

#[test]
fn perft_of_the_starting_position() {
    let mut start = Position::start();
    for (depth, expected) in [(1, 30), (2, 900), (3, 25_470), (4, 719_731), (5, 19_861_490)] {
        assert_eq!(perft(&mut start, depth), expected, "depth {depth}");
    }
}

#[test]
fn position_with_the_most_legal_moves() {
    let mut most = position("sfen R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1");
    assert_eq!(perft(&mut most, 1), 593);
}

/// See tools/make_legal_moves.py.
#[test]
fn same_moves_as_python_shogi() {
    let mut count = 0;
    for line in include_str!("legal_moves.txt").lines() {
        let fields: Vec<&str> = line.split('|').collect();
        let position: Position = fields[0].parse().unwrap();
        let mut moves: Vec<String> = legal_moves(&position).iter().map(|m| m.to_string()).collect();
        moves.sort();
        assert_eq!(moves.len(), fields[1].parse::<usize>().unwrap(), "{line}");
        let hash = moves.join(" ").bytes().fold(0xCBF2_9CE4_8422_2325_u64, |hash, byte| {
            (hash ^ byte as u64).wrapping_mul(0x100_0000_01B3)
        });
        assert_eq!(hash, u64::from_str_radix(fields[2], 16).unwrap(), "{line}");
        count += 1;
    }
    assert_eq!(count, 3000);
}

/// Captures and quiet moves together are all moves, each of them once.
#[test]
fn captures_and_quiet_moves_are_all_moves() {
    for line in include_str!("legal_moves.txt").lines().step_by(3) {
        let position: Position = line.split('|').next().unwrap().parse().unwrap();
        if position.in_check() {
            continue;
        }
        let pinned = position.pinned(position.side_to_move(), position.occupied());
        let (captures, quiets) =
            (legal_captures(&position, pinned), legal_quiets(&position, pinned));
        assert!(captures.iter().all(|mv| position.piece_on(mv.to()).is_some()));
        assert!(quiets.iter().all(|mv| position.piece_on(mv.to()).is_none()));
        let text = |moves: &[Move]| moves.iter().map(|mv| mv.to_string()).collect::<Vec<_>>();
        let mut parts = [text(&captures), text(&quiets)].concat();
        let mut all = text(&legal_moves(&position));
        parts.sort();
        all.sort();
        assert_eq!(parts, all, "{line}");
    }
}

/// The faster ways to ask must give the same answers as the simple ones.
#[test]
fn fast_answers_equal_the_simple_ones() {
    for line in include_str!("legal_moves.txt").lines().step_by(10) {
        let mut position: Position = line.split('|').next().unwrap().parse().unwrap();
        let occupied = position.occupied();
        for square in Square::all() {
            let simple = position.attackers_to(square, Color::Black, occupied)
                | position.attackers_to(square, Color::White, occupied);
            assert_eq!(position.all_attackers_to(square, occupied), simple, "{line} {square:?}");
        }
        for &mv in legal_moves(&position).iter() {
            position.play(mv);
            let (key, checkers) = (position.key(), position.checkers());
            position.undo();
            for known in [None, Some(!checkers.is_empty())] {
                position.play_knowing(mv, known);
                assert_eq!((position.key(), position.checkers()), (key, checkers), "{line} {mv}");
                position.undo();
            }
        }
    }
}

/// Every move that can be written down, legal or not, must be judged as the
/// generator does.
#[test]
fn judges_single_moves_correctly() {
    let squares: Vec<Square> = Square::all().collect();
    let mut every_move = vec![Move::NONE];
    for &to in &squares {
        every_move.extend(Kind::ALL[..Kind::HAND_COUNT].iter().map(|&kind| Move::drop(kind, to)));
        for &from in squares.iter().filter(|&&from| from != to) {
            every_move.extend([false, true].map(|promote| Move::board(from, to, promote)));
        }
    }
    let mut sides = [0; 2];
    for line in include_str!("legal_moves.txt").lines().step_by(10) {
        let position: Position = line.split('|').next().unwrap().parse().unwrap();
        let legal = legal_moves(&position);
        for &mv in &every_move {
            assert_eq!(movegen::is_legal(&position, mv), legal.contains(&mv), "{line} {mv}");
        }
        sides[(position.side_to_move() == Color::White) as usize] += 1;
    }
    assert!(sides.iter().all(|&count| count > 50));
}

/// Playing and taking back every move must restore the position exactly, and
/// the key updated move by move must equal the key of a fresh position.
#[test]
fn undo_restores_everything() {
    for line in include_str!("legal_moves.txt").lines().take(500) {
        let mut position: Position = line.split('|').next().unwrap().parse().unwrap();
        let before = format!("{position:?}");
        for &mv in legal_moves(&position).iter() {
            position.play(mv);
            let fresh: Position = position.to_string().parse().unwrap();
            assert_eq!(position.key(), fresh.key(), "{line} {mv}");
            assert_eq!(position.checkers(), fresh.checkers(), "{line} {mv}");
            position.undo();
            assert_eq!(format!("{position:?}"), before, "{line} {mv}");
        }
    }
}

#[test]
fn no_second_pawn_on_a_file() {
    let sfen = "4k4/9/9/9/9/4P4/9/9/4K4 b P 1";
    assert!(!is_legal(sfen, "P*5d"));
    assert!(is_legal(sfen, "P*4d"));
    // A promoted pawn does not count.
    assert!(is_legal("4k4/9/9/9/9/4+P4/9/9/4K4 b P 1", "P*5d"));
}

#[test]
fn no_piece_may_get_stuck() {
    let sfen = "4k4/9/9/9/9/9/9/9/4K4 b NLP 1";
    for (mv, legal) in [
        ("P*1a", false),
        ("P*1b", true),
        ("L*1a", false),
        ("L*1b", true),
        ("N*1a", false),
        ("N*1b", false),
        ("N*1c", true),
    ] {
        assert_eq!(is_legal(sfen, mv), legal, "{mv}");
    }
    // Moving there is only possible with promotion.
    assert!(!is_legal("k8/8P/9/9/9/9/9/9/4K4 b - 1", "1b1a"));
    assert!(is_legal("k8/8P/9/9/9/9/9/9/4K4 b - 1", "1b1a+"));
}

#[test]
fn no_mate_by_dropping_a_pawn() {
    // The king on 1a cannot take the pawn, which the gold on 2c protects, and
    // its own knight and Black's gold leave it no other square.
    let mate = "7nk/9/7G1/9/9/9/9/9/4K4 b P 1";
    assert!(!is_legal(mate, "P*1b"));
    // The same mate by *moving* a pawn is allowed.
    assert!(is_legal("7nk/9/7GP/9/9/9/9/9/4K4 b - 1", "1c1b"));
    // Not mate if another piece can take the pawn ...
    assert!(is_legal("7nk/5r3/7G1/9/9/9/9/9/4K4 b P 1", "P*1b"));
    // ... or if the king has a way out.
    assert!(is_legal("8k/9/7G1/9/9/9/9/9/4K4 b P 1", "P*1b"));
    // Dropping a lance instead is a legal mate.
    assert!(is_legal("7nk/9/7G1/9/9/9/9/9/4K4 b L 1", "L*1b"));
}

#[test]
fn a_pinned_piece_cannot_save_the_king_from_a_dropped_pawn() {
    // The silver on 2a could take on 1b, but it shields its king from the
    // rook on 9a, so the pawn drop is mate and therefore illegal.
    assert!(!is_legal("R6sk/9/7G1/9/9/9/9/9/4K4 b P 1", "P*1b"));
    assert!(is_legal("7sk/9/7G1/9/9/9/9/9/4K4 b P 1", "P*1b"));
}

#[test]
fn check_must_be_answered() {
    // A rook on 5a checks the king on 5i.
    let moves = legal_moves(&position("sfen 4r3k/9/9/9/9/9/9/3G5/4K4 b P 1"));
    let mut names: Vec<String> = moves.iter().map(|m| m.to_string()).collect();
    names.sort();
    let mut expected: Vec<String> = "bcdefgh".chars().map(|rank| format!("P*5{rank}")).collect();
    expected.extend(["5i4h", "5i4i", "5i6i", "6h5g", "6h5h"].map(String::from));
    expected.sort();
    assert_eq!(names, expected);
}

#[test]
fn a_pinned_piece_stays_on_its_line() {
    let sfen = "4r3k/9/9/9/9/9/4R4/9/4K4 b - 1";
    assert!(is_legal(sfen, "5g5a+"));
    assert!(is_legal(sfen, "5g5h"));
    assert!(!is_legal(sfen, "5g4g"));
}
