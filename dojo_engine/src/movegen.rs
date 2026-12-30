//! All legal moves of a position.
//!
//! "Legal" means every rule of the game: a player may not leave their own king
//! in check, drop a second pawn on a file (二歩), place a piece where it could
//! never move again (行き所のない駒), or give mate by dropping a pawn
//! (打ち歩詰め).
//!
//! Instead of trying each move and looking whether the king is safe, we work
//! out beforehand which squares help: when in check, only capturing the
//! checking piece or blocking its line does; and a pinned piece may only move
//! along the line to its king.

use crate::attacks::{attacks, between, line, step_attacks};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, Kind, Move, Square};

/// No position has more than 593 legal moves.
const MAX_MOVES: usize = 600;

/// A list of moves that needs no memory allocation.
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    fn new() -> MoveList {
        MoveList { moves: [Move::NONE; MAX_MOVES], len: 0 }
    }

    fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }
}

impl std::ops::Deref for MoveList {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

/// The three ranks where `color`'s pieces promote.
pub fn promotion_zone(color: Color) -> Bitboard {
    const BLACK: u128 = Bitboard::rank(0).0 | Bitboard::rank(1).0 | Bitboard::rank(2).0;
    const WHITE: u128 = Bitboard::rank(6).0 | Bitboard::rank(7).0 | Bitboard::rank(8).0;
    Bitboard(if color == Color::Black { BLACK } else { WHITE })
}

/// How many of the farthest ranks this piece may not stand on unpromoted,
/// because it could never move again.
const fn dead_ranks(kind: Kind) -> usize {
    match kind {
        Kind::Pawn | Kind::Lance => 1,
        Kind::Knight => 2,
        _ => 0,
    }
}

/// Squares where an unpromoted piece may stand.
pub fn allowed_squares(kind: Kind, color: Color) -> Bitboard {
    let mut allowed = Bitboard::ALL;
    for distance in 0..dead_ranks(kind) {
        let rank = if color == Color::Black { distance } else { 8 - distance };
        allowed &= !Bitboard::rank(rank);
    }
    allowed
}

pub fn legal_moves(position: &Position) -> MoveList {
    let mut list = MoveList::new();
    let us = position.side_to_move();
    let king = position.king(us);
    let checkers = position.checkers();

    king_moves(position, &mut list);
    if checkers.has_many() {
        return list; // two checks at once: only the king can help
    }

    // Where may the other pieces go?
    let (move_targets, drop_targets) = match checkers.first() {
        Some(checker) => {
            let blocks = between(king, checker);
            (checkers | blocks, blocks)
        }
        None => (!position.pieces(us), !position.occupied()),
    };
    board_moves(position, move_targets, &mut list);
    drops(position, drop_targets, &mut list);
    list
}

fn king_moves(position: &Position, list: &mut MoveList) {
    let us = position.side_to_move();
    let king = position.king(us);
    // Without the king itself: it cannot hide behind its own shadow when it
    // steps back along the line of a check.
    let occupied = position.occupied() ^ Bitboard::of(king);
    for to in step_attacks(Kind::King, us, king) & !position.pieces(us) {
        if position.attackers_to(to, us.other(), occupied).is_empty() {
            list.push(Move::board(king, to, false));
        }
    }
}

fn board_moves(position: &Position, targets: Bitboard, list: &mut MoveList) {
    let us = position.side_to_move();
    let king = position.king(us);
    let occupied = position.occupied();
    let pinned = position.pinned(us, occupied);
    let zone = promotion_zone(us);
    for from in position.pieces(us) ^ Bitboard::of(king) {
        let kind = position.piece_on(from).expect("one of our pieces").kind;
        let mut to_squares = attacks(kind, us, from, occupied) & targets;
        if pinned.contains(from) {
            to_squares &= line(king, from);
        }
        if kind.promoted().is_some() {
            // A piece may promote when it enters, leaves or moves within the zone.
            let promoting = if zone.contains(from) { to_squares } else { to_squares & zone };
            for to in promoting {
                list.push(Move::board(from, to, true));
            }
            to_squares &= allowed_squares(kind, us);
        }
        for to in to_squares {
            list.push(Move::board(from, to, false));
        }
    }
}

fn drops(position: &Position, targets: Bitboard, list: &mut MoveList) {
    if targets.is_empty() {
        return;
    }
    let us = position.side_to_move();
    for index in 0..Kind::HAND_COUNT {
        let kind = Kind::ALL[index];
        if position.hand(us, kind) == 0 {
            continue;
        }
        let mut squares = targets & allowed_squares(kind, us);
        if kind == Kind::Pawn {
            for pawn in position.pieces_of(us, Kind::Pawn) {
                squares &= !Bitboard::file(pawn.file()); // 二歩
            }
            // Only a pawn dropped right in front of the king gives check.
            let enemy_king = position.king(us.other());
            for head in step_attacks(Kind::Pawn, us.other(), enemy_king) & squares {
                if pawn_drop_is_mate(position, head) {
                    squares ^= Bitboard::of(head);
                }
            }
        }
        for to in squares {
            list.push(Move::drop(kind, to));
        }
    }
}

/// 打ち歩詰め: would dropping a pawn on `head`, right in front of the enemy
/// king, be mate? The enemy can only take the pawn or move the king; there is
/// no room to put a piece in between.
fn pawn_drop_is_mate(position: &Position, head: Square) -> bool {
    let us = position.side_to_move();
    let enemy = us.other();
    let king = position.king(enemy);
    let occupied = position.occupied() | Bitboard::of(head);

    let pinned = position.pinned(enemy, occupied);
    let takers = position.attackers_to(head, enemy, occupied) & !Bitboard::of(king);
    for taker in takers {
        if !pinned.contains(taker) || line(king, taker).contains(head) {
            return false;
        }
    }
    let without_king = occupied ^ Bitboard::of(king);
    (step_attacks(Kind::King, enemy, king) & !position.pieces(enemy))
        .all(|to| !position.attackers_to(to, us, without_king).is_empty())
}

/// Count all sequences of `depth` legal moves.
///
/// These counts are known for many positions, so they are the standard test
/// for a move generator: one wrong move anywhere changes the total.
pub fn perft(position: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(position);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut total = 0;
    for &mv in moves.iter() {
        position.play(mv);
        total += perft(position, depth - 1);
        position.undo();
    }
    total
}
