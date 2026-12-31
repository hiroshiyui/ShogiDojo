//! Fast answers to two questions about a single move, without playing it: does
//! it give check, and does it lose material?

use crate::attacks::{bishop_attacks, lance_attacks, line, rook_attacks, step_attacks};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::search::ordering::value;
use crate::types::{Kind, Move, Square};

/// What is worth knowing about both kings before looking at the moves.
pub struct Tactics {
    /// From these squares, a piece of ours of each kind would give check.
    check_squares: [Bitboard; Kind::COUNT],
    enemy_king: Square,
    /// See [`Position::shields`], for the king of each color.
    shields: [Bitboard; 2],
}

impl Tactics {
    pub fn new(position: &Position) -> Tactics {
        let us = position.side_to_move();
        let them = us.other();
        let king = position.king(them);
        let occupied = position.occupied();
        let diagonal = bishop_attacks(king, occupied);
        let straight = rook_attacks(king, occupied);
        // A piece of ours on square A attacks the king exactly if the same
        // piece of theirs on the king's square would attack A.
        let check_squares = Kind::ALL.map(|kind| {
            let steps = step_attacks(kind, them, king);
            match kind {
                Kind::Lance => lance_attacks(them, king, occupied),
                Kind::Bishop | Kind::Horse => steps | diagonal,
                Kind::Rook | Kind::Dragon => steps | straight,
                Kind::King => Bitboard::EMPTY,
                _ => steps,
            }
        });
        let shields = crate::types::Color::ALL.map(|color| position.shields(color, occupied));
        Tactics { check_squares, enemy_king: king, shields }
    }

    /// Our pieces that may only move along the line to our king.
    pub fn pinned(&self, position: &Position) -> Bitboard {
        let us = position.side_to_move();
        self.shields[us as usize] & position.pieces(us)
    }

    /// Would a piece of ours give check from this square by itself?
    pub fn attacks_king(&self, kind: Kind, square: Square) -> bool {
        self.check_squares[kind as usize].contains(square)
    }

    /// `kind` is the kind after the move.
    pub fn gives_check(&self, position: &Position, mv: Move, kind: Kind) -> bool {
        if self.attacks_king(kind, mv.to()) {
            return true;
        }
        // Moving out of the way of our own rook, bishop or lance.
        mv.from().is_some_and(|from| {
            self.shields[position.side_to_move().other() as usize].contains(from)
                && !line(self.enemy_king, from).contains(mv.to())
        })
    }

    /// Does the move win at least `threshold` if both sides then keep taking on
    /// that square, always with the cheapest piece, for as long as it pays?
    /// ("Static exchange evaluation", SEE)
    ///
    /// Unlike `ordering::exchange_gains`, this ignores the gain of a promotion,
    /// but knows that a pinned piece cannot take part.
    pub fn exchange_gains(&self, position: &Position, mv: Move, threshold: i32) -> bool {
        let to = mv.to();
        let victim = position.piece_on(to).map_or(0, |piece| value(piece.kind));
        let mut balance = victim - threshold;
        if balance < 0 {
            return false; // not enough even if nothing is taken back
        }
        let mover = match mv.from() {
            Some(from) => position.piece_on(from).expect("a piece to move").kind,
            None => mv.dropped().expect("a move without an origin is a drop"),
        };
        balance = value(mover) - balance;
        if balance <= 0 {
            return true; // enough even if the piece is lost
        }
        let mut occupied = position.occupied() | Bitboard::of(to);
        if let Some(from) = mv.from() {
            occupied ^= Bitboard::of(from);
        }
        let mut side = position.side_to_move();
        let mut attackers = position.all_attackers_to(to, occupied);
        // Who is ahead if the exchange ends now: 1 for the side that began it.
        let mut result = 1;
        loop {
            side = side.other();
            attackers &= occupied;
            let ours = attackers & position.pieces(side) & !self.shields[side as usize];
            let cheapest = ours
                .map(|square| (square, position.piece_on(square).expect("an attacker").kind))
                .min_by_key(|&(_, kind)| value(kind));
            let Some((square, kind)) = cheapest else { break };
            result ^= 1;
            if kind == Kind::King {
                // The king may only take if nobody can take back.
                let protected = !(attackers & position.pieces(side.other())).is_empty();
                return (result ^ protected as i32) != 0;
            }
            balance = value(kind) - balance;
            if balance < result {
                break;
            }
            occupied ^= Bitboard::of(square);
            // A rook, bishop or lance behind this piece can now join in.
            attackers |= position.sliders_to(to, occupied);
        }
        result != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;
    use crate::search::ordering;
    use crate::search::yaneuraou::memory::placed_kind;

    fn positions() -> impl Iterator<Item = Position> {
        let lines = include_str!("../../../tests/legal_moves.txt").lines().step_by(7);
        lines.map(|line| line.split('|').next().unwrap().parse().unwrap())
    }

    #[test]
    fn recognizes_every_check() {
        let mut checks = 0;
        for mut position in positions() {
            let tactics = Tactics::new(&position);
            for &mv in legal_moves(&position).iter() {
                let kind = placed_kind(&position, mv);
                let expected = tactics.gives_check(&position, mv, kind);
                position.play(mv);
                assert_eq!(position.in_check(), expected, "{mv} leads to {position}");
                checks += expected as usize;
                position.undo();
            }
        }
        assert!(checks > 500, "only {checks}");
    }

    /// Without pins and promotions, both ways to judge an exchange must agree.
    #[test]
    fn agrees_with_our_own_exchange_evaluation() {
        let mut compared = 0;
        for position in positions() {
            let tactics = Tactics::new(&position);
            if tactics.shields.iter().any(|shields| !shields.is_empty()) {
                continue;
            }
            for &mv in legal_moves(&position).iter().filter(|mv| !mv.is_promotion()) {
                for threshold in [-500, -100, 0, 1, 400] {
                    let ours = ordering::exchange_gains(&position, mv, threshold);
                    let new = tactics.exchange_gains(&position, mv, threshold);
                    assert_eq!(new, ours, "{position}: {mv} for {threshold}");
                    compared += 1;
                }
            }
        }
        assert!(compared > 5000, "only {compared}");
    }

    #[test]
    fn a_pinned_piece_cannot_take_back() {
        // The gold on 5b could take on 6c, but a lance pins it to its king.
        let pinned = "4k1r2/4g4/9/9/9/9/9/4L4/K8 b G 1";
        let free = "4k1r2/4g4/9/9/9/9/9/9/K8 b G 1";
        for (sfen, gains) in [(pinned, true), (free, false)] {
            let position: Position = sfen.parse().unwrap();
            let tactics = Tactics::new(&position);
            let mv = position.parse_move("G*6c").unwrap();
            assert_eq!(tactics.exchange_gains(&position, mv, 0), gains, "{sfen}");
        }
    }
}
