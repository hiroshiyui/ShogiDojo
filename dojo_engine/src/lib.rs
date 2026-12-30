//! A Shogi engine, written from scratch as a library.
//!
//! Read the modules in this order:
//!
//! 1. [`types`]: players, pieces, squares and moves
//! 2. [`bitboard`]: sets of squares packed into one number
//! 3. [`attacks`]: which squares a piece attacks
//! 4. [`position`]: the board; playing and taking back moves
//! 5. [`movegen`]: all legal moves
//! 6. [`rules`]: how a game ends: repetition (千日手), entering king (入玉宣言)
//! 7. [`sfen`]: positions and moves as text
//! 8. [`nnue`]: how good is a position? (the evaluation network)
//! 9. [`search`]: looking ahead to choose a move
//! 10. [`usi`]: talking to Shogi apps
// Only the processor-specific code in nnue/simd.rs may use `unsafe`.
#![deny(unsafe_code)]

#[cfg(test)]
extern crate self as dojo_engine; // for helpers shared with tests/

pub mod attacks;
pub mod bitboard;
pub mod movegen;
pub mod nnue;
pub mod position;
pub mod rules;
pub mod search;
pub mod sfen;
pub mod types;
pub mod usi;
mod zobrist;

pub use bitboard::Bitboard;
pub use movegen::{MoveList, legal_moves, perft};
pub use position::Position;
pub use types::{Color, Kind, Move, Piece, Square};
