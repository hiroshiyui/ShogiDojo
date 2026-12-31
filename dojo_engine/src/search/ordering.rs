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
//! 5. captures that lose material, such as a rook for a protected pawn

use crate::bitboard::Bitboard;
use crate::movegen::{MoveList, allowed_squares, promotion_zone};
use crate::position::Position;
use crate::types::{Color, Kind, Move};

use super::simple_policy::SimplePolicy;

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

/// If both players now capture on the target square as long as it pays, does
/// this move gain at least `threshold`? ("static exchange evaluation")
///
/// Taking a protected pawn with a rook looks like a gain of a pawn, but really
/// costs a rook. This sees it without a search. Pins and promotions while
/// recapturing are ignored.
pub fn exchange_gains(position: &Position, mv: Move, threshold: i32) -> bool {
    let to = mv.to();
    let mut kind = moving_kind(position, mv);
    let mut gain = position.piece_on(to).map_or(0, |piece| value(piece.kind));
    if mv.is_promotion() {
        let promoted = kind.promoted().expect("a piece that can promote");
        gain += value(promoted) - value(kind);
        kind = promoted;
    }
    // `balance`: what the player who just captured has above the threshold.
    let mut balance = gain - threshold;
    if balance < 0 {
        return false; // not enough even if nothing is taken back
    }
    balance -= value(kind);
    if balance >= 0 {
        return true; // enough even if the piece is lost
    }
    let mut occupied = position.occupied() | Bitboard::of(to);
    if let Some(from) = mv.from() {
        occupied ^= Bitboard::of(from);
    }
    let us = position.side_to_move();
    let mut side = us.other();
    loop {
        // Capture with the cheapest piece. Removing it from `occupied` may open
        // the line of a piece behind it.
        let attackers = position.attackers_to(to, side, occupied) & occupied;
        let cheapest = attackers
            .map(|square| (square, position.piece_on(square).expect("an attacker").kind))
            .min_by_key(|&(_, kind)| value(kind));
        // Whoever cannot, or need not, continue has lost this exchange.
        let Some((square, kind)) = cheapest else { return side != us };
        occupied ^= Bitboard::of(square);
        if kind == Kind::King {
            // The king may not capture a protected piece.
            let protected =
                !(position.attackers_to(to, side.other(), occupied) & occupied).is_empty();
            return if protected { side != us } else { side == us };
        }
        balance = -balance - 1 - value(kind);
        if balance >= 0 {
            return side == us;
        }
        side = side.other();
    }
}

/// Remembers which quiet moves were good.
pub struct History {
    /// `[color][piece kind][target square]`
    scores: Box<[[[i32; 81]; Kind::COUNT]; 2]>,
    /// Two killers for each distance from the root.
    killers: Vec<[Move; 2]>,
    /// How much to learn from a success, and what else to prefer.
    policy: SimplePolicy,
}

const HISTORY_LIMIT: i32 = 1 << 14;

impl History {
    pub fn new(max_ply: usize, policy: SimplePolicy) -> History {
        History {
            scores: Box::new([[[0; 81]; Kind::COUNT]; 2]),
            killers: vec![[Move::NONE; 2]; max_ply],
            policy,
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
        // A deeper search is better evidence.
        let bonus = (self.policy.history_per_depth * depth).min(HISTORY_LIMIT / 8);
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

    /// How good this quiet move was in other positions, from `-HISTORY_LIMIT`
    /// to `HISTORY_LIMIT`; 0 if unknown. Call it before the move is played.
    pub fn score(&self, position: &Position, mv: Move) -> i32 {
        self.get(position.side_to_move(), moving_kind(position, mv), mv)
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
        let policy = &history.policy;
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
                let promotion = if mv.is_promotion() { policy.promotion_capture } else { 0 };
                // A capture that loses material goes to the very end.
                let class = if exchange_gains(position, mv, 0) { 1 << 20 } else { -(1 << 20) };
                class + 16 * (victim + promotion) - value(kind)
            } else if mv == killers[0] {
                (1 << 19) + 1
            } else if mv == killers[1] {
                1 << 19
            } else {
                let promotion = if mv.is_promotion() { policy.promotion_quiet } else { 0 };
                history.get(us, kind, mv) + promotion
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_remembers_good_and_bad_moves() {
        let position = Position::start();
        let [good, bad, other] = ["2g2f", "9g9f", "7g7f"].map(|m| position.parse_move(m).unwrap());
        let mut history = History::new(4, SimplePolicy::default());
        history.reward(&position, good, &[bad], 5, 0);
        assert_eq!(history.score(&position, good), 750);
        assert_eq!(history.score(&position, bad), -750);
        assert_eq!(history.score(&position, other), 0);
        // However often it happens, the scores stay within the limit.
        for _ in 0..1000 {
            history.reward(&position, good, &[bad], 30, 0);
        }
        assert!((HISTORY_LIMIT / 2..=HISTORY_LIMIT).contains(&history.score(&position, good)));
        assert!((-HISTORY_LIMIT..=-HISTORY_LIMIT / 2).contains(&history.score(&position, bad)));
    }

    /// The exact result of the exchange, found by trying thresholds.
    fn gain(sfen: &str, mv: &str) -> i32 {
        let position: Position = sfen.parse().unwrap();
        let mv = position.parse_move(mv).unwrap();
        (-3000..3000).rev().find(|&t| exchange_gains(&position, mv, t)).unwrap()
    }

    #[test]
    fn exchanges() {
        let (pawn, silver, rook) = (value(Kind::Pawn), value(Kind::Silver), value(Kind::Rook));
        // An unprotected pawn.
        assert_eq!(gain("4k4/9/9/9/4p4/9/9/9/K3R4 b - 1", "5i5e"), pawn);
        // Protected by a lance: the rook is lost for it.
        assert_eq!(gain("4k4/9/9/4l4/4p4/9/9/9/K3R4 b - 1", "5i5e"), pawn - rook);
        // A second rook behind the first wins the silver that takes it.
        let two = "4k4/9/5s3/4p4/9/4R4/9/9/K3R4 b - 1";
        assert_eq!(gain(two, "5f5d"), pawn - rook + silver);
        // The king protects the pawn...
        assert_eq!(gain("9/4k4/4p4/9/9/9/9/9/K3R4 b - 1", "5i5c"), pawn - rook);
        // ... but may not take a protected piece.
        let guarded = "9/4k4/4p4/9/9/9/9/4R4/K3R4 b - 1";
        assert_eq!(gain(guarded, "5h5c"), pawn);
        // A silver dropped where a pawn attacks it.
        assert_eq!(gain("4k4/9/4p4/9/9/9/9/9/K8 b S 1", "S*5d"), -silver);
    }
}
