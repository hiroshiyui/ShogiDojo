//! How a game ends, apart from mate and resignation.

use crate::bitboard::Bitboard;
use crate::movegen::{legal_moves, promotion_zone};
use crate::position::Position;
use crate::types::{Color, Kind};

/// The result when a position occurs for the fourth time (千日手).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Repetition {
    /// The game is a draw (and is normally played again).
    Draw,
    /// One player gave check with every move in between (連続王手の千日手).
    /// That is forbidden, so this player loses.
    PerpetualCheckBy(Color),
}

/// The result of the game, from the rules alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    Win(Color),
    Draw,
}

/// Has this position occurred four times? Board, hands and side to move must
/// all be the same.
pub fn repetition(position: &Position) -> Option<Repetition> {
    occurred(position, 4)
}

/// Has this position occurred before, even once? If both players keep to their
/// moves, it will happen four times, so a search need not look further.
pub fn repeats(position: &Position) -> Option<Repetition> {
    occurred(position, 2)
}

/// The result if this is at least the `times`-th occurrence of the position.
fn occurred(position: &Position, times: usize) -> Option<Repetition> {
    let states = &position.states;
    let now = states.len() - 1;
    let key = states[now].key;
    let mut found = 1;
    let mut index = now;
    // The same player must be to move, so look at every second position.
    while index >= 2 {
        index -= 2;
        if states[index].key != key {
            continue;
        }
        found += 1;
        if found == times {
            // Since then, each player has made this many moves.
            let moves_each = (now - index) / 2;
            let always_checked =
                |color: Color| states[now].check_run[color as usize] as usize >= moves_each;
            return Some(match (always_checked(Color::Black), always_checked(Color::White)) {
                (true, false) => Repetition::PerpetualCheckBy(Color::Black),
                (false, true) => Repetition::PerpetualCheckBy(Color::White),
                // Both at once is hardly possible, and the rules do not say.
                _ => Repetition::Draw,
            });
        }
    }
    None
}

/// A player's points for the entering-king rule: 5 for each rook and bishop
/// and 1 for each other piece, counting pieces in hand and pieces in the
/// enemy camp, but not the king.
pub fn declaration_points(position: &Position, color: Color) -> usize {
    let camp = promotion_zone(color);
    let mut points = 0;
    for kind in Kind::ALL {
        let value = match kind.base() {
            Kind::King => continue,
            Kind::Rook | Kind::Bishop => 5,
            _ => 1,
        };
        points += value * (position.pieces_of(color, kind) & camp).len();
        if !kind.is_promoted() {
            points += value * position.hand(color, kind);
        }
    }
    points
}

/// 入玉宣言勝ち: may the side to move declare a win now (27-point rule, 27点法)?
///
/// - the king stands in the enemy camp and is not in check
/// - at least 10 other pieces stand in the enemy camp
/// - at least 28 points for Black, 27 for White
pub fn can_declare_win(position: &Position) -> bool {
    let us = position.side_to_move();
    let camp = promotion_zone(us);
    let king = Bitboard::of(position.king(us));
    let others = position.pieces(us) & camp & !king;
    let needed = if us == Color::Black { 28 } else { 27 };
    !(king & camp).is_empty()
        && !position.in_check()
        && others.len() >= 10
        && declaration_points(position, us) >= needed
}

/// Is the game over? A player without a legal move loses (there is no
/// stalemate draw in Shogi). A possible declaration does not end the game by
/// itself; see [`can_declare_win`].
pub fn outcome(position: &Position) -> Option<Outcome> {
    match repetition(position) {
        Some(Repetition::Draw) => return Some(Outcome::Draw),
        Some(Repetition::PerpetualCheckBy(loser)) => return Some(Outcome::Win(loser.other())),
        None => {}
    }
    if legal_moves(position).is_empty() {
        return Some(Outcome::Win(position.side_to_move().other()));
    }
    None
}
