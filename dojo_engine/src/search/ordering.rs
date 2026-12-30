//! In which order should the moves be tried?
//!
//! Alpha-beta is fast only if it finds a good move early: then it can prove
//! that the other moves are not better without searching them fully. So we
//! guess, and try first:
//!
//! 1. the best move from an earlier search of this position
//! 2. captures and promotions: a valuable victim taken by a cheap piece first
//! 3. "killers": quiet moves that refuted a neighbouring position
//! 4. other quiet moves, by how often they were good before ("history")

use crate::movegen::{MoveList, allowed_squares, promotion_zone};
use crate::position::Position;
use crate::types::{Color, Kind, Move};

/// Rough values of the pieces, used only to sort moves.
pub fn value(kind: Kind) -> i32 {
    match kind {
        Kind::Pawn => 90,
        Kind::Lance => 315,
        Kind::Knight => 405,
        Kind::Silver => 495,
        Kind::Gold | Kind::ProPawn | Kind::ProLance | Kind::ProKnight | Kind::ProSilver => 540,
        Kind::Bishop => 855,
        Kind::Rook => 990,
        Kind::Horse => 945,
        Kind::Dragon => 1395,
        Kind::King => 15_000,
    }
}

/// Moves that change the material: captures, and pawns that promote. The
/// quiescence search looks at these.
pub fn is_noisy(position: &Position, mv: Move) -> bool {
    position.piece_on(mv.to()).is_some()
        || mv.is_promotion()
            && mv.from().and_then(|from| position.piece_on(from)).map(|p| p.kind)
                == Some(Kind::Pawn)
}

/// Not promoting a pawn, bishop or rook is legal, but promoting is practically
/// always better. The search skips such moves to save time.
pub fn is_pointless(position: &Position, mv: Move) -> bool {
    let Some(from) = mv.from() else { return false };
    if mv.is_promotion() {
        return false;
    }
    let us = position.side_to_move();
    let kind = position.piece_on(from).expect("a piece to move").kind;
    let zone = promotion_zone(us);
    matches!(kind, Kind::Pawn | Kind::Bishop | Kind::Rook)
        && (zone.contains(from) || zone.contains(mv.to()))
        && allowed_squares(kind, us).contains(mv.to())
}

/// Remembers which quiet moves were good.
pub struct History {
    /// `[color][piece kind][target square]`
    scores: Box<[[[i32; 81]; Kind::COUNT]; 2]>,
    /// Two killers for each distance from the root.
    killers: Vec<[Move; 2]>,
}

const HISTORY_LIMIT: i32 = 1 << 14;

impl History {
    pub fn new(max_ply: usize) -> History {
        History {
            scores: Box::new([[[0; 81]; Kind::COUNT]; 2]),
            killers: vec![[Move::NONE; 2]; max_ply],
        }
    }

    fn slot(&mut self, position: &Position, mv: Move) -> &mut i32 {
        let us = position.side_to_move();
        &mut self.scores[us as usize][moving_kind(position, mv) as usize][mv.to().index()]
    }

    /// `best` refuted the position; the quiet moves tried before it did not.
    pub fn reward(
        &mut self,
        position: &Position,
        best: Move,
        tried: &[Move],
        depth: i32,
        ply: usize,
    ) {
        let killers = &mut self.killers[ply];
        if killers[0] != best {
            *killers = [best, killers[0]];
        }
        let bonus = (depth * depth).min(HISTORY_LIMIT / 8);
        self.adjust(position, best, bonus);
        for &mv in tried {
            self.adjust(position, mv, -bonus);
        }
    }

    fn adjust(&mut self, position: &Position, mv: Move, bonus: i32) {
        let slot = self.slot(position, mv);
        // The second part pulls the value back, so it never exceeds the limit.
        *slot += bonus - *slot * bonus.abs() / HISTORY_LIMIT;
    }

    fn get(&self, color: Color, kind: Kind, mv: Move) -> i32 {
        self.scores[color as usize][kind as usize][mv.to().index()]
    }
}

fn moving_kind(position: &Position, mv: Move) -> Kind {
    match mv.from() {
        Some(from) => position.piece_on(from).expect("a piece to move").kind,
        None => mv.dropped().expect("a move without an origin is a drop"),
    }
}

/// Gives the moves one after another, the most promising first.
///
/// It looks for the best remaining move each time instead of sorting all of
/// them, because often only the first few are needed.
pub struct Picker<'a> {
    moves: &'a MoveList,
    ranks: Vec<(i32, u16)>,
}

impl<'a> Picker<'a> {
    pub fn new(
        position: &Position,
        moves: &'a MoveList,
        first: Move,
        history: &History,
        ply: usize,
        only_noisy: bool,
    ) -> Picker<'a> {
        let us = position.side_to_move();
        let killers = history.killers[ply];
        let mut ranks = Vec::with_capacity(if only_noisy { 16 } else { moves.len() });
        for (index, &mv) in moves.iter().enumerate() {
            let noisy = is_noisy(position, mv);
            if only_noisy && !noisy || is_pointless(position, mv) {
                continue;
            }
            let kind = moving_kind(position, mv);
            let rank = if mv == first {
                i32::MAX
            } else if noisy {
                let victim = position.piece_on(mv.to()).map_or(0, |piece| value(piece.kind));
                let promotion = if mv.is_promotion() { 400 } else { 0 };
                (1 << 20) + 16 * (victim + promotion) - value(kind)
            } else if mv == killers[0] {
                (1 << 19) + 1
            } else if mv == killers[1] {
                1 << 19
            } else {
                history.get(us, kind, mv) + if mv.is_promotion() { 2000 } else { 0 }
            };
            ranks.push((rank, index as u16));
        }
        Picker { moves, ranks }
    }
}

impl Iterator for Picker<'_> {
    type Item = Move;

    fn next(&mut self) -> Option<Move> {
        let best = (0..self.ranks.len()).max_by_key(|&i| self.ranks[i])?;
        let (_, index) = self.ranks.swap_remove(best);
        Some(self.moves[index as usize])
    }
}
