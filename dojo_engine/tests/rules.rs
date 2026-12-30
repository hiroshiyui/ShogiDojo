//! Repetition, perpetual check, the entering-king declaration, and SFEN.

use dojo_engine::rules::{
    Outcome, Repetition, can_declare_win, declaration_points, outcome, repeats, repetition,
};
use dojo_engine::{Color, Move, Position, legal_moves, sfen};

fn sfen_position(text: &str) -> Position {
    text.parse().unwrap()
}

/// Play `cycle` again and again until the repetition rule applies.
fn repeat(position: &mut Position, cycle: [&str; 4]) -> (usize, Repetition) {
    for count in 1..=20 {
        let mv = position.parse_move(cycle[(count - 1) % 4]).unwrap();
        position.play(mv);
        if let Some(result) = repetition(position) {
            return (count, result);
        }
    }
    panic!("no repetition found");
}

#[test]
fn fourth_occurrence_is_a_draw() {
    let mut position = Position::start();
    let result = repeat(&mut position, ["2h3h", "8b7b", "3h2h", "7b8b"]);
    // The start counts as the first time, so three rounds of four moves.
    assert_eq!(result, (12, Repetition::Draw));
    assert_eq!(outcome(&position), Some(Outcome::Draw));
}

#[test]
fn perpetual_check_loses() {
    // Black's dragon chases the king with nothing but checks.
    let black = "8k/9/9/9/9/9/9/9/K6+R1 b - 1";
    let mut position = sfen_position(black);
    position.play(position.parse_move("2i1i").unwrap());
    let result = repeat(&mut position, ["1a2a", "1i2i", "2a1a", "2i1i"]);
    // The position before the first check comes back after 3, 7 and 11 moves.
    assert_eq!(result, (11, Repetition::PerpetualCheckBy(Color::Black)));
    assert_eq!(outcome(&position), Some(Outcome::Win(Color::White)));
}

/// A search already stops when a position comes back for the first time.
#[test]
fn repeats_notices_the_first_return() {
    let mut position = Position::start();
    for mv in ["2h3h", "8b7b", "3h2h", "7b8b"] {
        assert_eq!(repeats(&position), None);
        position.play(position.parse_move(mv).unwrap());
    }
    assert_eq!(repeats(&position), Some(Repetition::Draw));
    assert_eq!(repetition(&position), None);

    let mut position = sfen_position("8k/9/9/9/9/9/9/9/K6+R1 b - 1");
    for mv in ["2i1i", "1a2a", "1i2i", "2a1a"] {
        assert_eq!(repeats(&position), None);
        position.play(position.parse_move(mv).unwrap());
    }
    assert_eq!(repeats(&position), Some(Repetition::PerpetualCheckBy(Color::Black)));
}

#[test]
fn one_quiet_move_makes_it_an_ordinary_draw() {
    // The rook checks only every second time.
    let mut position = sfen_position("8k/9/9/9/9/9/9/9/K6R1 b - 1");
    position.play(position.parse_move("2i1i").unwrap());
    let (_, result) = repeat(&mut position, ["1a2a", "1i3i", "2a1a", "3i1i"]);
    assert_eq!(result, Repetition::Draw);
}

#[test]
fn different_hands_are_different_positions() {
    let one = sfen_position("4k4/9/9/9/9/9/9/9/4K4 b P 1");
    let two = sfen_position("4k4/9/9/9/9/9/9/9/4K4 b 2P 1");
    let white = sfen_position("4k4/9/9/9/9/9/9/9/4K4 b p 1");
    let turn = sfen_position("4k4/9/9/9/9/9/9/9/4K4 w P 1");
    let keys = [one.key(), two.key(), white.key(), turn.key()];
    for (i, a) in keys.iter().enumerate() {
        assert!(!keys[i + 1..].contains(a));
    }
}

#[test]
fn a_player_without_a_move_loses() {
    // Mate: the gold on 1b is protected by the gold on 1c.
    let mate = sfen_position("8k/8G/8G/9/9/9/9/9/K8 w - 1");
    assert!(legal_moves(&mate).is_empty());
    assert_eq!(outcome(&mate), Some(Outcome::Win(Color::Black)));
    assert_eq!(outcome(&Position::start()), None);
}

#[test]
fn declaration_needs_every_condition() {
    // King and 10 pieces in the camp. Dragon, horse (10) + 8 golds and
    // silvers (8) = 18 points, and the hand adds the rest.
    let camp = |hand: &str| sfen_position(&format!("+R+BGGGGSSK/SS7/9/9/9/9/9/9/k8 b {hand} 1"));
    let enough = camp("RB");
    assert_eq!(declaration_points(&enough, Color::Black), 28);
    assert!(can_declare_win(&enough));
    let short = camp("R4P");
    assert_eq!(declaration_points(&short, Color::Black), 27);
    assert!(!can_declare_win(&short));

    // Only 9 pieces besides the king, although there are enough points.
    let few = sfen_position("+R+BGGGGSSK/S8/9/9/9/9/9/9/k8 b RBP 1");
    assert_eq!(declaration_points(&few, Color::Black), 28);
    assert!(!can_declare_win(&few));

    // The king is outside the camp.
    let outside = sfen_position("+R+BGGGGSS1/SS7/9/8K/9/9/9/9/k8 b RB 1");
    assert!(!can_declare_win(&outside));

    // In check from the rook on 1i.
    let check = sfen_position("+R+BGGGGSSK/SS7/9/9/9/9/9/9/k7r b B5P 1");
    assert_eq!(declaration_points(&check, Color::Black), 28);
    assert!(check.in_check() && !can_declare_win(&check));
}

#[test]
fn white_needs_one_point_less() {
    let sfen = "K8/9/9/9/9/9/9/ss7/+r+bggggssk w r4p 1";
    let white = sfen_position(sfen);
    assert_eq!(declaration_points(&white, Color::White), 27);
    assert!(can_declare_win(&white));
}

#[test]
fn sfen_round_trip() {
    assert_eq!(Position::start().to_string(), sfen::START);
    for line in include_str!("legal_moves.txt").lines() {
        let position = sfen_position(line.split('|').next().unwrap());
        assert_eq!(sfen_position(&position.to_string()).key(), position.key());
    }
}

#[test]
fn move_round_trip() {
    for text in ["7g7f", "8h2b+", "P*5e", "R*1a"] {
        assert_eq!(text.parse::<Move>().unwrap().to_string(), text);
    }
    for text in ["", "7g", "7g7", "0a1a", "7j7f", "K*5e", "p*5e", "P*5e+", "7g7f++", "７六歩"] {
        assert!(text.parse::<Move>().is_err(), "{text}");
    }
}

#[test]
fn impossible_positions_are_rejected() {
    for text in [
        "",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1 b - 1", // 8 ranks
        "9/9/9/9/9/9/9/9/4K4 b - 1",                             // one king
        "4k4/9/9/9/9/9/9/9/4K5 b - 1",                           // 10 squares
        "4k4/9/9/9/9/9/9/9/4K4 x - 1",                           // side
        "4k4/9/9/9/9/9/9/9/4K4 b 3R 1",                          // three rooks
        "4k4/9/9/9/9/9/9/9/4K4 b K 1",                           // king in hand
        "4k4/9/9/9/9/9/9/9/4K4 b 2 1",                           // number only
        "4k4/9/9/9/9/P8/P8/9/4K4 b - 1",                         // two pawns
        "P3k4/9/9/9/9/9/9/9/4K4 b - 1",                          // stuck pawn
        "4k4/9/9/9/9/9/9/9/4+K4 b - 1",                          // promoted king
        "4k4/9/9/9/9/9/9/9/4R1K2 b - 1",                         // king can be taken
    ] {
        assert!(text.parse::<Position>().is_err(), "{text}");
    }
}

#[test]
fn usi_position_command() {
    let position = Position::from_usi("startpos moves 7g7f 3c3d 8h2b+").unwrap();
    assert_eq!(
        position.to_string(),
        "lnsgkgsnl/1r5+B1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/7R1/LNSGKGSNL w B 4"
    );
    assert!(Position::from_usi("startpos moves 7g7e").is_err());
    assert!(Position::from_usi("somewhere").is_err());
}

#[test]
fn a_pass_changes_only_the_side_to_move() {
    let mut position = Position::start();
    position.play(position.parse_move("7g7f").unwrap());
    let before = (position.to_string(), position.key());
    position.pass();
    assert_eq!(position.side_to_move(), Color::Black);
    assert_eq!(position.last_move(), Move::NONE);
    // The key equals that of the same position reached by ordinary means.
    let text = position.to_string();
    assert_eq!(position.key(), sfen_position(&text).key());
    position.undo();
    assert_eq!((position.to_string(), position.key()), before);
}
