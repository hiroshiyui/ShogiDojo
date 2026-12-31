//! What the search remembers about moves and about the network's mistakes.
//!
//! Our own profile keeps one number per move. YaneuraOu keeps many, because
//! whether a move is good depends on the situation. Each memory answers a
//! different question, and their answers are added up:
//!
//! - `quiet`: was this move good anywhere in this search?
//! - `near_root`: was it good within the first moves from the root?
//! - `follow`: was it good as an answer to a certain earlier move?
//! - `pawns`: was it good with the pawns placed like this?
//! - `captures`: was it good to take this kind of piece this way?
//!
//! The `corrections` are something else: how far the network's evaluation was
//! from what the search found later, in positions that look alike.
//!
//! One `Memory` takes 91 MB, most of it for `follow` and `pawns`. The sizes are
//! explained in `doc/nnue/Memory_Usage.md`.

use crate::position::Position;
use crate::types::{Color, Kind, Move, Square};
use crate::zobrist;

/// A piece (of either side) on a square: the usual index in these tables.
const PLACES: usize = 2 * Kind::COUNT * Square::COUNT;
/// One entry for each value of the 16 bits of a move.
const MOVES: usize = 1 << 16;
/// So many first moves have their own table in `near_root`.
pub const NEAR_ROOT: usize = 5;
const PAWN_SHAPES: usize = 1 << 13;
const CORRECTIONS: usize = 1 << 16;

/// The table in `follow` for the time after a pass, or before the root.
pub const AFTER_NOTHING: usize = 4 * PLACES;
/// The same for `follow_corrections`.
pub const NO_CORRECTION: usize = PLACES;

/// The highest value in each memory.
const QUIET_LIMIT: i32 = 7183;
const CAPTURE_LIMIT: i32 = 10_692;
const FOLLOW_LIMIT: i32 = 30_000;
const PAWN_LIMIT: i32 = 8192;
pub const CORRECTION_LIMIT: i32 = 1024;
const TABLE_MOVE_LIMIT: i32 = 8192;

pub struct Memory {
    quiet: Vec<i16>,
    near_root: Vec<i16>,
    follow: Vec<i16>,
    pawns: Vec<i16>,
    captures: Vec<i16>,
    /// By the pawns, by the small pieces, and by each side's other pieces.
    corrections: [Vec<i16>; 4],
    follow_corrections: Vec<i16>,
    /// How often the move from the table was the best one.
    table_move: i16,
}

/// Numbers that stand for parts of a position. Positions with the same pawns
/// have the same `pawns`, and so on. Pieces in hand do not count.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Shape {
    pub pawns: u64,
    /// Lances, knights, silvers and golds of both sides, also promoted.
    small: u64,
    /// Everything but pawns, for each side.
    others: [u64; 2],
}

impl Shape {
    pub const EMPTY: Shape = Shape { pawns: 0, small: 0, others: [0; 2] };

    pub fn of(position: &Position) -> Shape {
        let mut shape = Shape::default();
        for square in position.occupied() {
            let piece = position.piece_on(square).expect("an occupied square");
            shape.toggle(piece.color, piece.kind, square);
        }
        shape
    }

    /// Add a piece, or remove it: both are the same operation.
    fn toggle(&mut self, color: Color, kind: Kind, square: Square) {
        let key = zobrist::board(color, kind, square);
        if kind == Kind::Pawn {
            self.pawns ^= key;
            return;
        }
        self.others[color as usize] ^= key;
        if !matches!(kind, Kind::Bishop | Kind::Rook | Kind::Horse | Kind::Dragon | Kind::King) {
            self.small ^= key;
        }
    }

    /// The shape after a move. Call this before the move is played.
    pub fn after(mut self, position: &Position, mv: Move) -> Shape {
        let us = position.side_to_move();
        if let Some(victim) = position.piece_on(mv.to()) {
            self.toggle(victim.color, victim.kind, mv.to());
        }
        if let Some(from) = mv.from() {
            let kind = position.piece_on(from).expect("a piece to move").kind;
            self.toggle(us, kind, from);
        }
        self.toggle(us, placed_kind(position, mv), mv.to());
        self
    }
}

/// The kind of the moving piece after the move, so promoted if it promotes.
pub fn placed_kind(position: &Position, mv: Move) -> Kind {
    let Some(from) = mv.from() else {
        return mv.dropped().expect("a move without an origin is a drop");
    };
    let kind = position.piece_on(from).expect("a piece to move").kind;
    if mv.is_promotion() { kind.promoted().expect("a piece that can promote") } else { kind }
}

/// The index of a piece on a square.
pub fn place(color: Color, kind: Kind, square: Square) -> usize {
    (color as usize * Kind::COUNT + kind as usize) * Square::COUNT + square.index()
}

/// The table in `follow` for the time after a move.
pub fn follow_table(in_check: bool, capture: bool, place: usize) -> usize {
    (in_check as usize * 2 + capture as usize) * PLACES + place
}

/// Move a value towards the limit. The closer it is already, the less it
/// changes, so it can never pass the limit, and new results count more than old
/// ones.
fn nudge(value: &mut i16, bonus: i32, limit: i32) {
    let bonus = bonus.clamp(-limit, limit);
    let old = *value as i32;
    *value = (old + bonus - old * bonus.abs() / limit) as i16;
}

fn move_index(color: Color, mv: Move) -> usize {
    color as usize * MOVES + mv.bits() as usize
}

fn capture_index(place: usize, victim: Kind) -> usize {
    place * Kind::COUNT + victim as usize
}

fn pawn_index(shape: &Shape, place: usize) -> usize {
    (shape.pawns as usize & (PAWN_SHAPES - 1)) * PLACES + place
}

fn correction_index(key: u64, us: Color) -> usize {
    (key as usize & (CORRECTIONS - 1)) * 2 + us as usize
}

impl Default for Memory {
    /// The start values are slightly negative: a move that has never been tried
    /// is probably not a good one.
    fn default() -> Memory {
        Memory {
            quiet: vec![0; 2 * MOVES],
            near_root: vec![98; NEAR_ROOT * MOVES],
            follow: vec![-523; (4 * PLACES + 1) * PLACES],
            pawns: vec![-1238; PAWN_SHAPES * PLACES],
            captures: vec![UNUSED_CAPTURE as i16; PLACES * Kind::COUNT],
            corrections: std::array::from_fn(|_| vec![0; 2 * CORRECTIONS]),
            follow_corrections: vec![6; (PLACES + 1) * PLACES],
            table_move: 0,
        }
    }
}

impl Memory {
    /// `near_root` is only meaningful for one root position.
    pub fn start_search(&mut self) {
        self.near_root.fill(98);
    }

    pub fn quiet(&self, us: Color, mv: Move) -> i32 {
        self.quiet[move_index(us, mv)] as i32
    }

    pub fn near_root(&self, ply: usize, mv: Move) -> i32 {
        self.near_root[ply * MOVES + mv.bits() as usize] as i32
    }

    pub fn follow(&self, table: usize, place: usize) -> i32 {
        self.follow[table * PLACES + place] as i32
    }

    /// All values of `follow` for one table, by place. Reading many of them
    /// this way is faster.
    pub fn follow_values(&self, table: usize) -> &[i16] {
        &self.follow[table * PLACES..][..PLACES]
    }

    /// The same for `pawns`.
    pub fn pawn_values(&self, shape: &Shape) -> &[i16] {
        &self.pawns[pawn_index(shape, 0)..][..PLACES]
    }

    pub fn pawns(&self, shape: &Shape, place: usize) -> i32 {
        self.pawns[pawn_index(shape, place)] as i32
    }

    /// `victim` is `None` for a check that takes nothing.
    pub fn capture(&self, place: usize, victim: Option<Kind>) -> i32 {
        victim.map_or(UNUSED_CAPTURE, |kind| self.captures[capture_index(place, kind)] as i32)
    }

    pub fn table_move(&self) -> i32 {
        self.table_move as i32
    }

    pub fn add_quiet(&mut self, us: Color, mv: Move, bonus: i32) {
        nudge(&mut self.quiet[move_index(us, mv)], bonus, QUIET_LIMIT);
    }

    pub fn add_near_root(&mut self, ply: usize, mv: Move, bonus: i32) {
        nudge(&mut self.near_root[ply * MOVES + mv.bits() as usize], bonus, QUIET_LIMIT);
    }

    pub fn add_follow(&mut self, table: usize, place: usize, bonus: i32) {
        nudge(&mut self.follow[table * PLACES + place], bonus, FOLLOW_LIMIT);
    }

    pub fn add_pawns(&mut self, shape: &Shape, place: usize, bonus: i32) {
        nudge(&mut self.pawns[pawn_index(shape, place)], bonus, PAWN_LIMIT);
    }

    pub fn add_capture(&mut self, place: usize, victim: Kind, bonus: i32) {
        nudge(&mut self.captures[capture_index(place, victim)], bonus, CAPTURE_LIMIT);
    }

    pub fn add_table_move(&mut self, bonus: i32) {
        nudge(&mut self.table_move, bonus, TABLE_MOVE_LIMIT);
    }

    /// How wrong the network probably is here, in units of 1/131072 point.
    ///
    /// `last` tells the last move (its place) and the correction tables that
    /// belong to the moves two and four before this position.
    pub fn correction(&self, us: Color, shape: &Shape, last: Option<(usize, [usize; 2])>) -> i32 {
        let [pawns, small, black, white] = self.shape_slots(us, shape);
        let follow = last.map_or(8, |(place, tables)| {
            tables.iter().map(|table| self.follow_corrections[table * PLACES + place] as i32).sum()
        });
        12_153 * pawns + 8620 * small + 12_355 * (black + white) + 7982 * follow
    }

    fn shape_slots(&self, us: Color, shape: &Shape) -> [i32; 4] {
        let keys = [shape.pawns, shape.small, shape.others[0], shape.others[1]];
        std::array::from_fn(|i| self.corrections[i][correction_index(keys[i], us)] as i32)
    }

    /// Learn from a search result that was `bonus` better than the evaluation.
    pub fn learn_correction(
        &mut self,
        us: Color,
        shape: &Shape,
        last: Option<(usize, [usize; 2])>,
        bonus: i32,
    ) {
        let keys = [shape.pawns, shape.small, shape.others[0], shape.others[1]];
        for (i, weight) in [128, 153, 187, 187].into_iter().enumerate() {
            let slot = &mut self.corrections[i][correction_index(keys[i], us)];
            nudge(slot, bonus * weight / 128, CORRECTION_LIMIT);
        }
        if let Some((place, tables)) = last {
            for (table, weight) in tables.into_iter().zip([126, 63]) {
                let slot = &mut self.follow_corrections[table * PLACES + place];
                nudge(slot, bonus * weight / 128, CORRECTION_LIMIT);
            }
        }
    }
}

const UNUSED_CAPTURE: i32 = -678;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    #[test]
    fn values_stay_within_their_limit() {
        let mut value = 0;
        for _ in 0..100 {
            nudge(&mut value, 5000, QUIET_LIMIT);
        }
        assert!((7000..=7183).contains(&value));
        nudge(&mut value, -1000, QUIET_LIMIT); // bad news counts at once
        assert!(value < 5300);
        nudge(&mut value, -1_000_000, QUIET_LIMIT);
        assert!(value >= -7183);
    }

    /// If this fails, the size has changed: update `doc/nnue/Memory_Usage.md` too.
    #[test]
    fn needs_as_much_space_as_documented() {
        let memory = Memory::default();
        let mut numbers = [
            &memory.quiet,
            &memory.near_root,
            &memory.follow,
            &memory.pawns,
            &memory.captures,
            &memory.follow_corrections,
        ]
        .map(Vec::len)
        .iter()
        .sum::<usize>();
        numbers += memory.corrections.iter().map(Vec::len).sum::<usize>();
        assert_eq!(numbers * size_of::<i16>(), 90_635_808);
    }

    #[test]
    fn shapes_follow_the_moves() {
        for line in include_str!("../../../tests/legal_moves.txt").lines().step_by(40) {
            let mut position: Position = line.split('|').next().unwrap().parse().unwrap();
            let before = Shape::of(&position);
            for &mv in legal_moves(&position).iter() {
                let after = before.after(&position, mv);
                position.play(mv);
                assert_eq!(after, Shape::of(&position), "{position}: {mv}");
                position.undo();
            }
        }
    }

    #[test]
    fn learns_where_the_network_is_wrong() {
        let mut memory = Memory::default();
        let position = Position::start();
        let shape = Shape::of(&position);
        let before = memory.correction(Color::Black, &shape, None);
        for _ in 0..20 {
            memory.learn_correction(Color::Black, &shape, None, 200);
        }
        assert!(memory.correction(Color::Black, &shape, None) > before + 131_072);
        // The other side, and other shapes, are not affected.
        assert_eq!(memory.correction(Color::White, &shape, None), before);
        assert_eq!(memory.correction(Color::Black, &Shape::default(), None), before);
    }
}
