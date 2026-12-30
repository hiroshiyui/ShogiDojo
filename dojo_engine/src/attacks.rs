//! Which squares does a piece attack?
//!
//! Pieces that move one step (and the knight) need only a table. Sliding
//! pieces (lance, bishop, rook) stop at the first piece in their way: we take
//! the full ray from a table, find the first occupied square on it, and cut
//! off everything behind that square.
//!
//! All tables are calculated by the compiler, so nothing has to be set up
//! when the program starts.

use crate::bitboard::Bitboard;
use crate::types::{Color, Kind, Square};

/// Steps as (file, rank) differences, for Black. White's are mirrored.
const UP: (i32, i32) = (0, -1);
const DOWN: (i32, i32) = (0, 1);
const LEFT: (i32, i32) = (1, 0); // files are numbered from right to left
const RIGHT: (i32, i32) = (-1, 0);
const UP_LEFT: (i32, i32) = (1, -1);
const UP_RIGHT: (i32, i32) = (-1, -1);
const DOWN_LEFT: (i32, i32) = (1, 1);
const DOWN_RIGHT: (i32, i32) = (-1, 1);

/// Ray directions. The first four go towards higher square numbers, the last
/// four towards lower ones; `ray_attacks` relies on that.
const RAY_DIRECTIONS: [(i32, i32); 8] =
    [DOWN, LEFT, UP_LEFT, DOWN_LEFT, UP, RIGHT, UP_RIGHT, DOWN_RIGHT];
const RAY_DOWN: usize = 0;
const RAY_UP: usize = 4;
const ROOK_RAYS: [usize; 4] = [0, 1, 4, 5];
const BISHOP_RAYS: [usize; 4] = [2, 3, 6, 7];

const fn shifted(square: usize, step: (i32, i32)) -> Option<usize> {
    let file = (square / 9) as i32 + step.0;
    let rank = (square % 9) as i32 + step.1;
    if file < 0 || file > 8 || rank < 0 || rank > 8 {
        None
    } else {
        Some((file * 9 + rank) as usize)
    }
}

const fn steps_of(kind: Kind) -> &'static [(i32, i32)] {
    match kind {
        Kind::Pawn => &[UP],
        Kind::Knight => &[(1, -2), (-1, -2)],
        Kind::Silver => &[UP, UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT],
        Kind::Gold | Kind::ProPawn | Kind::ProLance | Kind::ProKnight | Kind::ProSilver => {
            &[UP, UP_LEFT, UP_RIGHT, LEFT, RIGHT, DOWN]
        }
        Kind::King => &[UP, DOWN, LEFT, RIGHT, UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT],
        // The steps a horse and a dragon have in addition to sliding.
        Kind::Horse => &[UP, DOWN, LEFT, RIGHT],
        Kind::Dragon => &[UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT],
        Kind::Lance | Kind::Bishop | Kind::Rook => &[],
    }
}

/// `STEPS[color][kind][square]`
static STEPS: [[[Bitboard; 81]; Kind::COUNT]; 2] = {
    let mut table = [[[Bitboard::EMPTY; 81]; Kind::COUNT]; 2];
    let mut kind = 0;
    while kind < Kind::COUNT {
        let steps = steps_of(Kind::ALL[kind]);
        let mut square = 0;
        while square < 81 {
            let mut i = 0;
            while i < steps.len() {
                let (file, rank) = steps[i];
                if let Some(to) = shifted(square, (file, rank)) {
                    table[0][kind][square].0 |= 1 << to;
                }
                if let Some(to) = shifted(square, (-file, -rank)) {
                    table[1][kind][square].0 |= 1 << to;
                }
                i += 1;
            }
            square += 1;
        }
        kind += 1;
    }
    table
};

/// `RAYS[direction][square]`: all squares in that direction, to the edge.
static RAYS: [[Bitboard; 81]; 8] = make_rays();

const fn make_rays() -> [[Bitboard; 81]; 8] {
    let mut table = [[Bitboard::EMPTY; 81]; 8];
    let mut direction = 0;
    while direction < 8 {
        let mut square = 0;
        while square < 81 {
            let mut here = square;
            while let Some(next) = shifted(here, RAY_DIRECTIONS[direction]) {
                table[direction][square].0 |= 1 << next;
                here = next;
            }
            square += 1;
        }
        direction += 1;
    }
    table
}

/// For two squares on one line: (the squares between them, the whole line).
/// Both are empty if the squares are not on a common line.
static LINES: [[(Bitboard, Bitboard); 81]; 81] = {
    let rays = make_rays();
    let mut table = [[(Bitboard::EMPTY, Bitboard::EMPTY); 81]; 81];
    let mut direction = 0;
    while direction < 8 {
        let opposite = (direction + 4) % 8;
        // UP_LEFT is opposite DOWN_RIGHT, but DOWN_LEFT is opposite UP_RIGHT.
        let opposite = match direction {
            2 => 7,
            3 => 6,
            6 => 3,
            7 => 2,
            _ => opposite,
        };
        let mut a = 0;
        while a < 81 {
            let line = rays[direction][a].0 | rays[opposite][a].0 | 1 << a;
            let mut b = a;
            while let Some(next) = shifted(b, RAY_DIRECTIONS[direction]) {
                b = next;
                let between = rays[direction][a].0 & rays[opposite][b].0;
                table[a][b] = (Bitboard(between), Bitboard(line));
            }
            a += 1;
        }
        direction += 1;
    }
    table
};

#[inline]
fn ray_attacks(direction: usize, square: Square, occupied: Bitboard) -> Bitboard {
    let ray = RAYS[direction][square.index()];
    let blockers = ray.0 & occupied.0;
    if blockers == 0 {
        return ray;
    }
    // The nearest blocker has the lowest number on a rising ray, and the
    // highest number on a falling one.
    let nearest =
        if direction < 4 { blockers.trailing_zeros() } else { 127 - blockers.leading_zeros() };
    Bitboard(ray.0 ^ RAYS[direction][nearest as usize].0)
}

pub fn lance_attacks(color: Color, square: Square, occupied: Bitboard) -> Bitboard {
    let direction = if color == Color::Black { RAY_UP } else { RAY_DOWN };
    ray_attacks(direction, square, occupied)
}

pub fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    BISHOP_RAYS.iter().fold(Bitboard::EMPTY, |all, &d| all | ray_attacks(d, square, occupied))
}

pub fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    ROOK_RAYS.iter().fold(Bitboard::EMPTY, |all, &d| all | ray_attacks(d, square, occupied))
}

/// The one-step (and knight) part of a piece's attacks.
#[inline]
pub fn step_attacks(kind: Kind, color: Color, square: Square) -> Bitboard {
    STEPS[color as usize][kind as usize][square.index()]
}

/// All squares a piece attacks, including squares with pieces of its own side.
pub fn attacks(kind: Kind, color: Color, square: Square, occupied: Bitboard) -> Bitboard {
    let steps = step_attacks(kind, color, square);
    match kind {
        Kind::Lance => lance_attacks(color, square, occupied),
        Kind::Bishop | Kind::Horse => steps | bishop_attacks(square, occupied),
        Kind::Rook | Kind::Dragon => steps | rook_attacks(square, occupied),
        _ => steps,
    }
}

/// The squares strictly between two squares, if they share a line.
#[inline]
pub fn between(a: Square, b: Square) -> Bitboard {
    LINES[a.index()][b.index()].0
}

/// The whole line through two squares, edge to edge, if they share one.
#[inline]
pub fn line(a: Square, b: Square) -> Bitboard {
    LINES[a.index()][b.index()].1
}
