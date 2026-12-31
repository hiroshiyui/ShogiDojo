//! In which order are the moves tried?
//!
//! The better the order, the more the search can skip, so this matters more
//! than anything else. The moves come in stages, and later ones are only
//! generated if the search still needs them: often the first move is enough.
//!
//! 1. the best move from the table of known positions
//! 2. captures that do not lose material
//! 3. promising quiet moves, sorted by what the memories say
//! 4. captures that lose material
//! 5. the other quiet moves

use super::memory::{Memory, NEAR_ROOT, Shape, place, placed_kind};
use super::tactics::Tactics;
use crate::movegen::{legal_captures, legal_moves, legal_quiets};
use crate::position::Position;
use crate::search::ordering::{is_pointless, value};
use crate::search::policy::Policy;
use crate::types::Move;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    First,
    MakeCaptures,
    GoodCaptures,
    MakeQuiets,
    GoodQuiets,
    BadCaptures,
    BadQuiets,
    MakeEvasions,
    /// Hand out what is left in the list, the best first.
    Rest,
    /// Only captures that win at least `threshold`.
    WinningCaptures,
}

/// What the picker looks at. It changes during the search, so it is passed in
/// again for every move.
#[derive(Clone, Copy)]
pub struct Sight<'a> {
    pub position: &'a Position,
    pub memory: &'a Memory,
    pub policy: &'a Policy,
    pub tactics: &'a Tactics,
    pub shape: &'a Shape,
}

pub struct Picker {
    stage: Stage,
    after_first: Stage,
    first: Move,
    /// The moves of this stage that have not been handed out, with their value.
    moves: Vec<(i32, Move)>,
    bad_captures: std::collections::VecDeque<Move>,
    ply: usize,
    /// The tables that belong to the moves 1, 2, 3, 4 and 6 before this one.
    follow: [usize; 5],
    threshold: i32,
    pub skip_quiets: bool,
}

impl Picker {
    fn new(first: Move, after_first: Stage) -> Picker {
        Picker {
            stage: Stage::First,
            after_first,
            first,
            moves: Vec::new(),
            bad_captures: Default::default(),
            ply: 0,
            follow: [super::memory::AFTER_NOTHING; 5],
            threshold: 0,
            skip_quiets: false,
        }
    }

    /// All moves, for the main search. `first` must be legal, or `Move::NONE`.
    pub fn all(position: &Position, first: Move, ply: usize, follow: [usize; 5]) -> Picker {
        let stage = if position.in_check() { Stage::MakeEvasions } else { Stage::MakeCaptures };
        Picker { ply, follow, ..Picker::new(first, stage) }
    }

    /// For the quiescence search: captures, or everything when in check.
    pub fn tactical(position: &Position, first: Move, last: usize) -> Picker {
        let mut picker = Picker::all(position, first, usize::MAX, [last; 5]);
        picker.skip_quiets = !position.in_check();
        picker
    }

    /// Only captures that win at least `threshold`.
    pub fn winning(position: &Position, first: Move, threshold: i32) -> Picker {
        let capture = first != Move::NONE && position.piece_on(first.to()).is_some();
        let first = if capture { first } else { Move::NONE };
        Picker { threshold, ..Picker::new(first, Stage::WinningCaptures) }
    }

    /// The next move, or `None` at the end.
    pub fn next(&mut self, sight: Sight) -> Option<Move> {
        loop {
            match self.stage {
                Stage::First => {
                    self.stage = self.after_first;
                    if self.stage == Stage::WinningCaptures {
                        self.add_captures(sight);
                    }
                    if self.first != Move::NONE {
                        return Some(self.first);
                    }
                }
                Stage::MakeCaptures => {
                    self.add_captures(sight);
                    // The quiescence search judges captures by itself.
                    self.stage =
                        if self.ply == usize::MAX { Stage::Rest } else { Stage::GoodCaptures };
                }
                Stage::GoodCaptures => {
                    let Some((value, mv)) = self.take_best() else {
                        self.stage = Stage::MakeQuiets;
                        continue;
                    };
                    if sight.tactics.exchange_gains(
                        sight.position,
                        mv,
                        -value / sight.policy.order_loss,
                    ) {
                        return Some(mv);
                    }
                    self.bad_captures.push_back(mv);
                }
                Stage::MakeQuiets => {
                    if !self.skip_quiets {
                        self.add_quiets(sight);
                    }
                    self.stage = Stage::GoodQuiets;
                }
                Stage::GoodQuiets => {
                    if !self.skip_quiets
                        && let Some((value, mv)) = self.take_best()
                    {
                        // Those below come last, after the losing captures.
                        if value > sight.policy.order_promising {
                            return Some(mv);
                        }
                        self.moves.push((value, mv)); // its turn comes later
                    }
                    self.stage = Stage::BadCaptures;
                }
                Stage::BadCaptures => match self.bad_captures.pop_front() {
                    Some(mv) => return Some(mv),
                    None => self.stage = Stage::BadQuiets,
                },
                Stage::BadQuiets if self.skip_quiets => return None,
                Stage::BadQuiets | Stage::Rest => return self.take_best().map(|(_, mv)| mv),
                Stage::MakeEvasions => {
                    self.add_evasions(sight);
                    self.stage = Stage::Rest;
                }
                Stage::WinningCaptures => {
                    let (_, mv) = self.take_best()?;
                    if sight.tactics.exchange_gains(sight.position, mv, self.threshold) {
                        return Some(mv);
                    }
                }
            }
        }
    }

    /// Finding the best move again and again is cheaper than sorting, because
    /// the search usually stops after a few.
    fn take_best(&mut self) -> Option<(i32, Move)> {
        let mut best = 0;
        let mut highest = i32::MIN;
        for (index, &(value, _)) in self.moves.iter().enumerate() {
            if value >= highest {
                (best, highest) = (index, value);
            }
        }
        (!self.moves.is_empty()).then(|| self.moves.swap_remove(best))
    }

    fn add(&mut self, sight: Sight, moves: &[Move], rate: impl Fn(Move) -> i32) {
        self.moves.reserve(moves.len());
        for &mv in moves {
            if mv != self.first && !is_pointless(sight.position, mv) {
                self.moves.push((rate(mv), mv));
            }
        }
    }

    fn add_captures(&mut self, sight: Sight) {
        let us = sight.position.side_to_move();
        self.add(
            sight,
            &legal_captures(sight.position, sight.tactics.pinned(sight.position)),
            |mv| {
                let victim = sight.position.piece_on(mv.to()).expect("a capture").kind;
                let place = place(us, placed_kind(sight.position, mv), mv.to());
                sight.memory.capture(place, Some(victim))
                    + sight.policy.order_victim * value(victim)
            },
        );
    }

    fn add_quiets(&mut self, sight: Sight) {
        let Sight { position, memory, policy, tactics, shape } = sight;
        let us = position.side_to_move();
        let ply = self.ply;
        let follow = self.follow.map(|table| memory.follow_values(table));
        let pawns = memory.pawn_values(shape);
        self.add(sight, &legal_quiets(position, tactics.pinned(position)), |mv| {
            let kind = placed_kind(position, mv);
            let place = place(us, kind, mv.to());
            let mut value = policy.order_quiet * memory.quiet(us, mv)
                + policy.order_pawns * pawns[place] as i32;
            value += follow.iter().map(|values| values[place] as i32).sum::<i32>();
            if tactics.attacks_king(kind, mv.to())
                && tactics.exchange_gains(position, mv, -policy.order_check_loss)
            {
                value += policy.order_check; // a check that does not lose the piece
            }
            if ply < NEAR_ROOT {
                value += policy.order_near_root * memory.near_root(ply, mv) / (1 + ply as i32);
            }
            value
        });
    }

    fn add_evasions(&mut self, sight: Sight) {
        let us = sight.position.side_to_move();
        let last = self.follow[0];
        self.add(sight, &legal_moves(sight.position), |mv| {
            if let Some(victim) = sight.position.piece_on(mv.to()) {
                return value(victim.kind) + (1 << 28);
            }
            let place = place(us, placed_kind(sight.position, mv), mv.to());
            sight.memory.quiet(us, mv) + sight.memory.follow(last, place)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn collect(position: &Position, mut picker: Picker, memory: &Memory) -> Vec<Move> {
        let (tactics, shape) = (Tactics::new(position), Shape::of(position));
        let policy = &Policy::default();
        let sight = Sight { position, memory, policy, tactics: &tactics, shape: &shape };
        std::iter::from_fn(|| picker.next(sight)).collect()
    }

    fn positions() -> impl Iterator<Item = Position> {
        let lines = include_str!("../../../tests/legal_moves.txt").lines().step_by(20);
        lines.map(|line| line.split('|').next().unwrap().parse().unwrap())
    }

    #[test]
    fn hands_out_every_move_once() {
        let memory = Memory::default();
        for position in positions() {
            let legal = legal_moves(&position);
            let useful: HashSet<Move> =
                legal.iter().copied().filter(|&mv| !is_pointless(&position, mv)).collect();
            for first in [Move::NONE, legal.first().copied().unwrap_or(Move::NONE)] {
                let picker = Picker::all(&position, first, 0, [0; 5]);
                let moves = collect(&position, picker, &memory);
                let different: HashSet<Move> = moves.iter().copied().collect();
                assert_eq!(moves.len(), different.len(), "{position}");
                assert!(different.is_superset(&useful), "{position}");
                assert!(moves.iter().all(|mv| legal.contains(mv)), "{position}");
                assert!(first == Move::NONE || moves[0] == first);
            }
        }
    }

    #[test]
    fn leaves_out_quiet_moves_when_asked() {
        let memory = Memory::default();
        for position in positions().filter(|position| !position.in_check()) {
            let captures =
                |moves: &[Move]| moves.iter().all(|mv| position.piece_on(mv.to()).is_some());
            let mut picker = Picker::all(&position, Move::NONE, 0, [0; 5]);
            picker.skip_quiets = true;
            let all = collect(&position, picker, &memory);
            assert!(captures(&all));
            let tactical = Picker::tactical(&position, Move::NONE, 0);
            assert_eq!(collect(&position, tactical, &memory).len(), all.len());
            let winning = Picker::winning(&position, Move::NONE, 1);
            let winning = collect(&position, winning, &memory);
            assert!(captures(&winning) && winning.len() <= all.len());
        }
    }

    #[test]
    fn good_memories_come_first() {
        let mut memory = Memory::default();
        let position = Position::start();
        let mv = position.parse_move("9g9f").unwrap();
        memory.add_quiet(position.side_to_move(), mv, 1000);
        let moves = collect(&position, Picker::all(&position, Move::NONE, 0, [0; 5]), &memory);
        assert_eq!(moves[0], mv);
    }
}
