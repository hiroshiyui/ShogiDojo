//! Keeping the first layer's sums up to date while moves are played.

use super::features::{Change, active};
use super::network::{Network, WIDTH};
use crate::position::Position;
use crate::types::{Color, Move};

/// The first layer's sums for one position, for each player's view.
#[derive(Clone)]
struct Accumulator {
    sums: [[i16; WIDTH]; 2],
    /// Many positions in a search are never evaluated, so a sum is only
    /// calculated when it is needed.
    ready: [bool; 2],
    /// What the move to this position changed.
    change: Change,
}

/// Evaluates positions along a line of moves.
///
/// Call [`play`](Evaluator::play) and [`undo`](Evaluator::undo) together with
/// those of the position.
pub struct Evaluator<'a> {
    network: &'a Network,
    stack: Vec<Accumulator>,
    /// Number of entries in use. Old entries are kept, to avoid allocations.
    len: usize,
}

impl<'a> Evaluator<'a> {
    /// Start at any position.
    pub fn new(network: &'a Network) -> Evaluator<'a> {
        let empty =
            Accumulator { sums: [[0; WIDTH]; 2], ready: [false; 2], change: Change::default() };
        Evaluator { network, stack: vec![empty], len: 1 }
    }

    /// Note a move. `position` must be the one *before* the move.
    pub fn play(&mut self, position: &Position, mv: Move) {
        self.push(Change::of(position, mv));
    }

    fn push(&mut self, change: Change) {
        if self.len == self.stack.len() {
            self.stack.push(self.stack[0].clone());
        }
        let next = &mut self.stack[self.len];
        next.ready = [false; 2];
        next.change = change;
        self.len += 1;
    }

    /// Note a pass: no piece changes.
    pub fn pass(&mut self) {
        self.push(Change::default());
    }

    /// Take back the last move or pass.
    ///
    /// # Panics
    /// If no move has been played.
    pub fn undo(&mut self) {
        assert!(self.len > 1, "there is no move to take back");
        self.len -= 1;
    }

    /// The score for the side to move; about 100 for the advantage of a pawn.
    pub fn evaluate(&mut self, position: &Position) -> i32 {
        for view in Color::ALL {
            self.prepare(position, view);
        }
        let sums = &self.stack[self.len - 1].sums;
        let us = position.side_to_move();
        self.network.propagate(&sums[us as usize], &sums[us.other() as usize])
    }

    /// Make the current sum of one view ready.
    fn prepare(&mut self, position: &Position, view: Color) {
        let (set, side) = (self.network.set, view as usize);
        let last = self.len - 1;
        // Go back to the latest position whose sum is known.
        let mut known = last;
        while !self.stack[known].ready[side] {
            if known == 0 || self.stack[known].change.needs_refresh(set, view) {
                self.refresh(position, view);
                return;
            }
            known -= 1;
        }
        // From there on, `view`'s king has not moved (or it does not matter).
        let king = position.king(view);
        for index in known + 1..=last {
            let (before, after) = self.stack.split_at_mut(index);
            let (old, new) = (&before[index - 1], &mut after[0]);
            let mut pairs = new.change.inputs(set, view, king);
            let row = |input| self.network.first_row(input);
            let backend = self.network.backend;
            let target = &mut new.sums[side];
            match (pairs.next(), pairs.next()) {
                (Some((out, into)), None) => {
                    backend.update(target, &old.sums[side], row(into), row(out));
                }
                (Some((out1, into1)), Some((out2, into2))) => {
                    let (removed, added) = ([row(out1), row(out2)], [row(into1), row(into2)]);
                    backend.update_two(target, &old.sums[side], added, removed);
                }
                // A pass, or a move of the enemy king, which HalfKP does not see.
                _ => *target = old.sums[side],
            }
            new.ready[side] = true;
        }
    }

    /// Calculate the current sum from the beginning.
    fn refresh(&mut self, position: &Position, view: Color) {
        let network = self.network;
        let current = &mut self.stack[self.len - 1];
        let sum = &mut current.sums[view as usize];
        *sum = network.first_bias;
        active(network.set, position, view, |input| {
            network.backend.add(sum, network.first_row(input));
        });
        current.ready[view as usize] = true;
    }
}
