//! Random numbers for position keys ("Zobrist hashing").
//!
//! Every fact about a position ("black rook on 2h", "white holds 3 pawns")
//! has its own random number. A position's key is all of its numbers combined
//! with XOR. A move changes only a few facts, so the key is updated with a few
//! XORs, and two equal positions always have the same key.

use crate::types::{Color, Kind, Square};

const fn next(state: &mut u64) -> u64 {
    // The "splitmix64" random number generator.
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

static BOARD: [[[u64; 81]; Kind::COUNT]; 2] = {
    let mut table = [[[0; 81]; Kind::COUNT]; 2];
    let mut state = 1;
    let mut i = 0;
    while i < 2 * Kind::COUNT * 81 {
        table[i / (Kind::COUNT * 81)][i / 81 % Kind::COUNT][i % 81] = next(&mut state);
        i += 1;
    }
    table
};

/// `HANDS[color][kind][count]`; holding none is 0.
static HANDS: [[[u64; 19]; Kind::HAND_COUNT]; 2] = {
    let mut table = [[[0; 19]; Kind::HAND_COUNT]; 2];
    let mut state = 2;
    let mut i = 0;
    while i < 2 * Kind::HAND_COUNT * 19 {
        if i % 19 != 0 {
            table[i / (Kind::HAND_COUNT * 19)][i / 19 % Kind::HAND_COUNT][i % 19] =
                next(&mut state);
        }
        i += 1;
    }
    table
};

pub const WHITE_TO_MOVE: u64 = 0x5A17_C3E9_0B8D_46F3;

#[inline]
pub fn board(color: Color, kind: Kind, square: Square) -> u64 {
    BOARD[color as usize][kind as usize][square.index()]
}

#[inline]
pub fn hand(color: Color, kind: Kind, count: usize) -> u64 {
    HANDS[color as usize][kind as usize][count]
}
