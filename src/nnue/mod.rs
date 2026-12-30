//! The evaluation: a small neural network that says who is better.
//!
//! ShogiDojo trains the network (see `doc/nnue/NNUE_Training.md` there) and
//! writes an `nn.bin`. Here we only use it, but millions of times per move,
//! so speed is everything:
//!
//! 1. [`features`] turns the pieces into input numbers.
//! 2. [`accumulator`] adds up the first layer's weights for these inputs. After
//!    a move only one or two pieces have changed, so it corrects the old sum.
//!    This is the "Efficiently Updatable" in the name NNUE.
//! 3. [`network`] reads the file and calculates the small remaining layers.
//! 4. [`simd`] does the inner loops with instructions that calculate many
//!    numbers at once.
//!
//! [`Evaluator`] puts these together.

pub mod accumulator;
pub mod features;
pub mod network;
#[allow(unsafe_code)]
mod simd;

pub use accumulator::Evaluator;
pub use network::{LoadError, Network};
pub use simd::Backend;
