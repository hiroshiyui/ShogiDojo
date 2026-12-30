//! The network's inputs.
//!
//! Every piece except the kings has a number, called **BonaPiece**, that says
//! what it is and where: "my pawn on 7f", "the enemy's second pawn in hand".
//! There are 1,548. The position is described twice, once from each player's
//! view: for White the board is turned around, and "mine" and "the enemy's"
//! are swapped.
//!
//! The numbers must be exactly those used in training (`features.py` in
//! ShogiDojo) and by YaneuraOu.

use crate::position::Position;
use crate::types::{Color, Kind, Move, Square};

pub const BONA_PIECES: usize = 1548;
/// A position always has 38 pieces besides the kings.
pub const PIECES: usize = 38;

/// Which inputs a network uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FeatureSet {
    /// The pieces, and the squares of both kings. Small network.
    Kp,
    /// Each piece combined with the square of my own king. Large network.
    HalfKp,
}

impl FeatureSet {
    pub const fn inputs(self) -> usize {
        match self {
            FeatureSet::Kp => BONA_PIECES + 2 * Square::COUNT,
            FeatureSet::HalfKp => Square::COUNT * BONA_PIECES,
        }
    }
}

/// First number of each kind on the board, for my pieces. The enemy's follow
/// 81 later. Promoted small pieces move like a gold and count as one.
const BOARD: [usize; Kind::COUNT] = {
    let mut table = [0; Kind::COUNT];
    table[Kind::Pawn as usize] = 90;
    table[Kind::Lance as usize] = 252;
    table[Kind::Knight as usize] = 414;
    table[Kind::Silver as usize] = 576;
    table[Kind::Gold as usize] = 738;
    table[Kind::ProPawn as usize] = 738;
    table[Kind::ProLance as usize] = 738;
    table[Kind::ProKnight as usize] = 738;
    table[Kind::ProSilver as usize] = 738;
    table[Kind::Bishop as usize] = 900;
    table[Kind::Horse as usize] = 1062;
    table[Kind::Rook as usize] = 1224;
    table[Kind::Dragon as usize] = 1386;
    table
};

/// First number of each kind in hand: (mine, the enemy's). The second piece of
/// that kind has the next number, and so on.
const HAND: [(usize, usize); Kind::HAND_COUNT] = {
    let mut table = [(0, 0); Kind::HAND_COUNT];
    table[Kind::Pawn as usize] = (1, 20);
    table[Kind::Lance as usize] = (39, 44);
    table[Kind::Knight as usize] = (49, 54);
    table[Kind::Silver as usize] = (59, 64);
    table[Kind::Gold as usize] = (69, 74);
    table[Kind::Bishop as usize] = (79, 82);
    table[Kind::Rook as usize] = (85, 88);
    table
};

/// The square as `view` sees it.
fn seen(square: Square, view: Color) -> usize {
    match view {
        Color::Black => square.index(),
        Color::White => 80 - square.index(),
    }
}

/// A piece in one place, as (color, kind, square) or as the n-th in hand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Placed {
    Board(Color, Kind, Square),
    Hand(Color, Kind, usize),
    King(Color, Square),
}

/// The input for one placed piece, seen by `view`, whose king is on `king`.
/// `None` if this feature set has no input for it.
fn input(set: FeatureSet, placed: Placed, view: Color, king: Square) -> Option<usize> {
    let piece = match placed {
        Placed::Board(color, kind, square) => {
            BOARD[kind as usize] + if color == view { 0 } else { 81 } + seen(square, view)
        }
        Placed::Hand(color, kind, nth) => {
            let (mine, enemy) = HAND[kind as usize];
            (if color == view { mine } else { enemy }) + nth
        }
        Placed::King(color, square) => {
            return match set {
                FeatureSet::HalfKp => None,
                FeatureSet::Kp if color == view => Some(BONA_PIECES + seen(square, view)),
                FeatureSet::Kp => Some(BONA_PIECES + 81 + seen(square, view)),
            };
        }
    };
    Some(match set {
        FeatureSet::Kp => piece,
        FeatureSet::HalfKp => seen(king, view) * BONA_PIECES + piece,
    })
}

/// Call `add` with every active input of a position.
pub fn active(set: FeatureSet, position: &Position, view: Color, mut add: impl FnMut(usize)) {
    let king = position.king(view);
    let mut count = 0;
    let mut add_placed = |placed| {
        if let Some(index) = input(set, placed, view, king) {
            add(index);
        }
    };
    for square in position.occupied() {
        let piece = position.piece_on(square).expect("an occupied square");
        if piece.kind == Kind::King {
            add_placed(Placed::King(piece.color, square));
        } else {
            add_placed(Placed::Board(piece.color, piece.kind, square));
            count += 1;
        }
    }
    for color in Color::ALL {
        for index in 0..Kind::HAND_COUNT {
            let kind = Kind::ALL[index];
            for nth in 0..position.hand(color, kind) {
                add_placed(Placed::Hand(color, kind, nth));
                count += 1;
            }
        }
    }
    // Pieces missing from the game (handicap) count as number 0, as in training.
    for _ in count..PIECES {
        add(match set {
            FeatureSet::Kp => 0,
            FeatureSet::HalfKp => seen(king, view) * BONA_PIECES,
        });
    }
}

/// What a move changes: up to two pieces leave their place and get a new one.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Change {
    moved: [Option<(Placed, Placed)>; 2],
    /// The player whose king moved.
    pub king_moved: Option<Color>,
}

impl Change {
    /// `position` is the one *before* the move.
    pub fn of(position: &Position, mv: Move) -> Change {
        let us = position.side_to_move();
        let to = mv.to();
        let mut change = Change::default();
        let Some(from) = mv.from() else {
            let kind = mv.dropped().expect("a move without an origin is a drop");
            // With n in hand, the numbers 0 to n-1 are active: the last one goes.
            let last = position.hand(us, kind) - 1;
            change.moved[0] = Some((Placed::Hand(us, kind, last), Placed::Board(us, kind, to)));
            return change;
        };
        let kind = position.piece_on(from).expect("a piece to move").kind;
        change.moved[0] = Some(if kind == Kind::King {
            change.king_moved = Some(us);
            (Placed::King(us, from), Placed::King(us, to))
        } else {
            let after = if mv.is_promotion() { kind.promoted().unwrap_or(kind) } else { kind };
            (Placed::Board(us, kind, from), Placed::Board(us, after, to))
        });
        if let Some(victim) = position.piece_on(to) {
            let base = victim.kind.base();
            change.moved[1] = Some((
                Placed::Board(victim.color, victim.kind, to),
                Placed::Hand(us, base, position.hand(us, base)),
            ));
        }
        change
    }

    /// The changed inputs, as (removed, added) pairs. `king` is the square of
    /// `view`'s king, which must not have moved if the set is HalfKP.
    pub fn inputs(
        &self,
        set: FeatureSet,
        view: Color,
        king: Square,
    ) -> impl Iterator<Item = (usize, usize)> {
        self.moved.into_iter().flatten().filter_map(move |(old, new)| {
            Some((input(set, old, view, king)?, input(set, new, view, king)?))
        })
    }

    /// Must `view`'s sum be calculated from the beginning after this move?
    /// With HalfKP all inputs depend on the own king's square.
    pub fn needs_refresh(&self, set: FeatureSet, view: Color) -> bool {
        set == FeatureSet::HalfKp && self.king_moved == Some(view)
    }
}
