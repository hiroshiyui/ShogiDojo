//! The search profile `yaneuraou`: an imitation of YaneuraOu (やねうら王).
//!
//! This follows the search of YaneuraOu 9.40 by Motohiro Isozaki (やねうらお) and
//! others, which itself follows Stockfish. We wrote it anew in Rust, on top of
//! our own rules, network and table, but its ideas, its structure and its
//! numbers are theirs: <https://github.com/yaneurao/YaneuraOu>, GNU GPL v3.
//!
//! Our profile `dojo` uses the same search with numbers of its own, see
//! [`super::policy`].
//!
//! ## Why a second search?
//!
//! Our first search (`super::Searcher::node`, the profile `simple`) grew one
//! tested technique at a time.
//! YaneuraOu's techniques depend on each other: it can shorten moves boldly,
//! because its move order is good, and because it looks again when a shortened
//! move turns out well. Tested one by one, some of them would look useless. So
//! this search takes them all together.
//!
//! ## How it differs from our first search
//!
//! - **Expectations.** Each position is a *main-line* node (`Node::Main`), one
//!   where a good reply will probably end the search at once (`cut`), or one
//!   where every move must be refuted (the rest). Shortening depends on it.
//! - **Fine steps.** Moves are shortened in steps of 1/1024 move, from about ten
//!   signals, and also captures and checks are shortened.
//! - **Memories.** See [`memory`]. They stay from one move of the game to the
//!   next.
//! - **Corrections.** The search learns where the network is usually wrong.
//!
//! ## What is left out
//!
//! YaneuraOu's division of the thinking time, and the vote between threads about
//! the best move. Memories are not shared between threads. The search for a mate
//! in one is missing too: it gained nothing that we could prove, see
//! `doc/nnue/Search_Techniques.md`.
//!
//! The numbers belong to scores in which a pawn is worth 90, like ours.

pub mod memory;
mod numbers;
mod picker;
mod tactics;

use super::table::{Bound, Entry, NO_EVALUATION};
use super::{
    INFINITE, MATE, MATE_LIMIT, MAX_EVALUATION, MAX_PLY, REPETITION_WIN, Searcher, Style,
    score_from_table, score_to_table,
};
use crate::movegen::{is_legal, legal_moves};
use crate::position::Position;
use crate::rules::can_declare_win;
use crate::search::ordering::value;
use crate::search::policy::Policy;
use crate::types::{Color, Kind, Move, Square};
use crate::zobrist;
pub use memory::Memory;
use memory::{
    AFTER_NOTHING, CORRECTION_LIMIT, NEAR_ROOT, NO_CORRECTION, Shape, follow_table, place,
    placed_kind,
};
pub use numbers::NUMBERS;
use picker::{Picker, Sight};
use tactics::Tactics;

/// Stands for "no score", for example as the evaluation when in check. Higher
/// than every score, as in YaneuraOu, because some comparisons rely on it.
const NO_SCORE: i32 = INFINITE + 2;
/// Shortening is counted in these parts of a move.
const ONE_MOVE: i32 = 1024;
/// The search looks up to 7 moves back, also from the root.
const BEFORE_ROOT: usize = 7;

/// Depths in the table that are not real depths.
const QUIESCENCE_DEPTH: i32 = 0;
const VISITED_ONLY: i32 = -2;
/// The table cannot store negative depths.
const DEPTH_OFFSET: i32 = 3;

/// Scores that decide the game. Margins mean nothing there.
fn is_win(score: i32) -> bool {
    score > MAX_EVALUATION
}

fn is_loss(score: i32) -> bool {
    score < -MAX_EVALUATION
}

fn is_decisive(score: i32) -> bool {
    is_win(score) || is_loss(score)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Node {
    Root,
    /// Part of the best line, so its exact score matters.
    Main,
    /// Only asks "better than alpha, or not?".
    Test,
}

/// What the search knows about one position of the current line.
#[derive(Clone, Copy)]
struct Frame {
    /// The move played from here, or `Move::NONE` for a pass.
    played: Move,
    captured: Option<Kind>,
    /// The memory tables that belong to `played`.
    follow: usize,
    follow_correction: usize,
    /// The moves of the game up to here lead to positions with this shape.
    shape: Shape,
    /// The corrected evaluation, or [`NO_SCORE`].
    evaluation: i32,
    /// How good `played` was in the past.
    past: i32,
    move_count: i32,
    in_check: bool,
    /// Was the position in the table?
    known: bool,
    /// Is it, or was it once, part of the best line?
    main_line: bool,
    /// How often a reply ended the search in the positions after this one.
    cuts: i32,
    /// How much `played` is being shortened, in whole moves.
    shortened: i32,
    /// Have all moves so far followed the best line of the previous depth?
    follows_best_line: bool,
    /// The move to leave out, or `Move::NONE`; see `singular`.
    excluded: Move,
}

const EMPTY_FRAME: Frame = Frame {
    played: Move::NONE,
    captured: None,
    follow: AFTER_NOTHING,
    follow_correction: NO_CORRECTION,
    shape: Shape::EMPTY,
    evaluation: NO_SCORE,
    past: 0,
    move_count: 0,
    in_check: false,
    known: false,
    main_line: false,
    cuts: 0,
    shortened: 0,
    follows_best_line: false,
    excluded: Move::NONE,
};

/// A position of the game or the current line, to recognize repetitions.
#[derive(Clone, Copy)]
struct Visit {
    /// The key of the board without the pieces in hand.
    board: u64,
    /// The hand of the side to move.
    hand: [u8; Kind::HAND_COUNT],
    since_pass: usize,
    /// How often exactly this position was there before.
    times: usize,
    /// The nearest earlier position that decides something: how many moves ago
    /// it was, and the score for the side to move.
    repeats: Option<(usize, i32)>,
}

/// The score when the pieces on the board are the same as before, but one side
/// has more in hand (優等局面). That is nearly a win: this side can go on
/// without having lost anything. Not a proof, so it is not "decisive".
const SUPERIOR: i32 = MAX_EVALUATION;

struct RootMove {
    mv: Move,
    score: i32,
    /// Averages over all depths so far.
    average: i32,
    average_of_squares: i64,
}

/// The first moves that were tried at a node, to correct their memories later.
#[derive(Default)]
struct Tried {
    moves: Vec<Move>,
}

impl Tried {
    fn push(&mut self, mv: Move) {
        if self.moves.len() < 32 {
            self.moves.push(mv);
        }
    }
}

/// An entry of the table, with its score seen from this position.
#[derive(Clone, Copy)]
struct Known {
    mv: Move,
    score: i32,
    depth: i32,
    bound: Bound,
    main_line: bool,
    evaluation: i32,
}

impl Known {
    const NOTHING: Known = Known {
        mv: Move::NONE,
        score: NO_SCORE,
        depth: -DEPTH_OFFSET,
        bound: Bound::Unknown,
        main_line: false,
        evaluation: NO_EVALUATION,
    };

    fn has_score(&self) -> bool {
        self.score != NO_SCORE
    }

    fn at_least(&self) -> bool {
        matches!(self.bound, Bound::Exact | Bound::Lower)
    }

    /// Does the score also hold on the far side of `limit`?
    fn proves(&self, limit: i32, at_least: bool) -> bool {
        self.has_score()
            && (self.score >= limit) == at_least
            && match self.bound {
                Bound::Exact => true,
                Bound::Lower => at_least,
                Bound::Upper => !at_least,
                Bound::Unknown => false,
            }
    }
}

pub(super) struct Imitation<'a> {
    base: Searcher<'a>,
    /// The numbers of the profile, `yaneuraou` or `dojo`.
    policy: &'a Policy,
    memory: Memory,
    frames: Vec<Frame>,
    visits: Vec<Visit>,
    root_moves: Vec<RootMove>,
    /// The width of the window at the root.
    root_width: i32,
    /// The best line of the previous depth.
    last_line: Vec<Move>,
    /// The best move of the current depth so far, even if it is not complete.
    so_far: Option<(i32, Vec<Move>)>,
    /// Which thread this is.
    number: usize,
    /// `LOGS[n]` is proportional to the logarithm of n.
    logs: [i32; 601],
}

impl<'a> Style<'a> for Imitation<'a> {
    fn base(&mut self) -> &mut Searcher<'a> {
        &mut self.base
    }

    /// Search from the root, first with a very small window around the average
    /// of the earlier scores.
    fn root(&mut self, _previous: i32, depth: i32) -> i32 {
        self.base.root_depth = depth;
        self.so_far = None;
        let best = &self.root_moves[0];
        let spread = (best.average_of_squares.abs() / self.policy.window_spread as i64)
            .min(INFINITE as i64) as i32;
        let mut width = self.policy.window + (self.number % 8) as i32 + spread;
        let (mut alpha, mut beta) = (-INFINITE, INFINITE);
        if best.average != -INFINITE {
            alpha = (best.average - width).max(-INFINITE);
            beta = (best.average + width).min(INFINITE);
        }
        let mut failed_high = 0;
        loop {
            self.root_width = beta - alpha;
            // A move that is better than expected need not be searched as
            // deeply to be sure.
            let score = self.node(Node::Root, alpha, beta, (depth - failed_high).max(1), 0, false);
            // Stable: moves without a new score keep their order.
            self.root_moves.sort_by_key(|root| -root.score);
            if self.base.stopped {
                return score;
            }
            if score <= alpha && alpha > -INFINITE {
                beta = alpha;
                alpha = (score - width).max(-INFINITE);
                failed_high = 0;
            } else if score >= beta && beta < INFINITE {
                alpha = alpha.max(beta - width);
                beta = (score + width).min(INFINITE);
                failed_high += 1;
            } else {
                self.last_line = self.base.lines[0].clone();
                return score;
            }
            width += (width / self.policy.window_growth).max(1);
        }
    }

    fn so_far(&mut self) -> Option<(i32, Vec<Move>)> {
        self.so_far.take().filter(|(score, _)| !is_loss(*score))
    }

    fn finish(self: Box<Self>) {
        let mut memories = self.base.table.memories.lock().expect("no thread panics");
        memories.push(self.memory);
    }
}

impl<'a> Imitation<'a> {
    pub fn new(base: Searcher<'a>, policy: &'a Policy, number: usize) -> Imitation<'a> {
        let kept = base.table.memories.lock().expect("no thread panics").pop();
        let mut memory = kept.unwrap_or_default();
        memory.start_search();
        let mut frames = vec![EMPTY_FRAME; BEFORE_ROOT + MAX_PLY + 4];
        frames[BEFORE_ROOT].shape = Shape::of(&base.position);
        let root_moves = legal_moves(&base.position)
            .iter()
            .map(|&mv| RootMove { mv, score: -INFINITE, average: -INFINITE, average_of_squares: 0 })
            .collect();
        let logs = std::array::from_fn(|n| {
            (policy.less_growth as f64 / 128.0 * (n.max(1) as f64).ln()) as i32
        });
        let visits = visits_of_game(&base.position);
        Imitation {
            base,
            policy,
            memory,
            frames,
            visits,
            root_moves,
            root_width: 1,
            last_line: Vec::new(),
            so_far: None,
            number,
            logs,
        }
    }

    /// Play a move, and note what the next positions want to know about it.
    /// `gives_check` is `None` if we have not looked yet.
    fn play(&mut self, mv: Move, gives_check: Option<bool>, ply: usize) {
        self.base.count_node();
        let position = &self.base.position;
        let us = position.side_to_move();
        let place = place(us, placed_kind(position, mv), mv.to());
        let captured = position.piece_on(mv.to()).map(|piece| piece.kind);
        let here = ply + BEFORE_ROOT;
        let frame = &mut self.frames[here];
        frame.played = mv;
        frame.captured = captured;
        frame.follow = follow_table(frame.in_check, captured.is_some(), place);
        frame.follow_correction = place;
        self.frames[here + 1].shape = self.frames[here].shape.after(position, mv);
        self.base.evaluator.play(&self.base.position, mv);
        self.base.position.play_knowing(mv, gives_check);
        self.base.table.prepare(self.base.position.key());
        let visit = Visit::new(&self.base.position, &self.visits, false);
        self.visits.push(visit);
    }

    fn pass(&mut self, ply: usize) {
        let here = ply + BEFORE_ROOT;
        let frame = &mut self.frames[here];
        frame.played = Move::NONE;
        frame.captured = None;
        frame.follow = AFTER_NOTHING;
        frame.follow_correction = NO_CORRECTION;
        self.frames[here + 1].shape = self.frames[here].shape;
        self.base.evaluator.pass();
        self.base.position.pass();
        let visit = Visit::new(&self.base.position, &self.visits, true);
        self.visits.push(visit);
    }

    fn undo(&mut self) {
        self.base.undo();
        self.visits.pop();
    }

    fn known(&self, ply: usize) -> Option<Known> {
        let entry = self.base.table.get(self.base.position.key())?;
        let score = match entry.bound {
            Bound::Unknown => NO_SCORE,
            _ => score_from_table(entry.score, ply),
        };
        // Two positions with the same key are very unlikely, but playing an
        // impossible move would crash.
        let mv = if is_legal(&self.base.position, entry.mv) { entry.mv } else { Move::NONE };
        let Entry { bound, main_line, evaluation, .. } = entry;
        let depth = entry.depth - DEPTH_OFFSET;
        Some(Known { mv, score, depth, bound, main_line, evaluation })
    }

    /// Put what we know into the table. Its score is seen from this position.
    fn store(&self, known: Known, ply: usize) {
        let entry = Entry {
            mv: known.mv,
            score: if known.has_score() { score_to_table(known.score, ply) } else { 0 },
            depth: known.depth + DEPTH_OFFSET,
            bound: known.bound,
            main_line: known.main_line,
            evaluation: known.evaluation,
        };
        self.base.table.improve(self.base.position.key(), entry);
    }

    /// What the network says about this position. Usually the table knows it.
    fn evaluate(&mut self, known: &Known) -> i32 {
        if known.evaluation != NO_EVALUATION { known.evaluation } else { self.base.evaluate() }
    }

    /// The end of the game by repetition, if it applies.
    fn repetition(&self, ply: usize) -> Option<i32> {
        let visit = self.visits.last().expect("the current position");
        // A position from before the root counts only when it is the fourth
        // time. Otherwise the players may still choose another way.
        let (_, score) =
            visit.repeats.filter(|&(distance, _)| distance < ply || visit.times >= 3)?;
        Some(if score == 0 { self.draw() } else { score })
    }

    /// Almost 0. The small differences keep the search from getting stuck in
    /// repetitions that all look the same.
    fn draw(&self) -> i32 {
        (self.base.nodes & 2) as i32 - 1
    }

    /// The last move before `here`, as the correction memory wants it.
    fn last_for_correction(&self, here: usize) -> Option<(usize, [usize; 2])> {
        let last = &self.frames[here - 1];
        (last.played != Move::NONE).then(|| {
            let tables = [here - 2, here - 4].map(|before| self.frames[before].follow_correction);
            (last.follow_correction, tables)
        })
    }

    fn correction(&self, here: usize) -> i32 {
        let us = self.base.position.side_to_move();
        self.memory.correction(us, &self.frames[here].shape, self.last_for_correction(here))
    }

    /// Search `depth` more moves. `ply` is the distance from the root. `cut`
    /// says that a good reply will probably end the search here.
    ///
    /// As in our own search, the result is exact only between `alpha` and
    /// `beta`, and means nothing when the search was stopped.
    fn node(
        &mut self,
        node: Node,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cut: bool,
    ) -> i32 {
        let main = node != Node::Test;
        let root = node == Node::Root;
        // Every move must be refuted here.
        let all = !main && !cut;
        if depth <= 0 {
            return self.quiescence(main, alpha, beta, ply);
        }
        depth = depth.min(MAX_PLY as i32 - 1);
        if main {
            self.base.lines[ply].clear();
        }
        if self.base.stopped {
            return 0;
        }
        let policy = self.policy;
        let here = ply + BEFORE_ROOT;
        let us = self.base.position.side_to_move();
        let in_check = self.base.position.in_check();
        let last = self.frames[here - 1];
        self.frames[here].in_check = in_check;
        self.frames[here].move_count = 0;
        self.frames[here].follows_best_line =
            root || last.follows_best_line && self.last_line.get(ply - 1) == Some(&last.played);
        if !root {
            if let Some(score) = self.repetition(ply) {
                return score;
            }
            if ply >= MAX_PLY {
                return self.draw();
            }
            // A mate closer to the root is already known: nothing here matters.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        // The square of the last move, unless it was a pass.
        let last_square = (last.played != Move::NONE).then(|| last.played.to());
        let last_was_capture = last.captured.is_some();
        let last_shortened = last.shortened;
        self.frames[here - 1].shortened = 0;
        self.frames[here].past = 0;
        self.frames[here + 2].cuts = 0;

        // 1. Is the answer in the table?
        let excluded = self.frames[here].excluded;
        let complete = excluded == Move::NONE;
        let found = self.known(ply);
        let hit = found.is_some();
        let mut known = found.unwrap_or(Known::NOTHING);
        if root {
            known.mv = self.root_moves[0].mv;
        }
        self.frames[here].known = hit;
        if complete {
            self.frames[here].main_line = main || known.main_line;
        }
        let main_line = self.frames[here].main_line;
        let known_is_capture =
            known.mv != Move::NONE && self.base.position.piece_on(known.mv.to()).is_some();
        if !main
            && complete
            && known.depth > depth - (known.score <= beta) as i32
            && known.proves(beta, known.score >= beta)
            && (cut == (known.score >= beta) || depth > 5)
        {
            if known.mv != Move::NONE && known.score >= beta {
                if !known_is_capture {
                    self.learn_quiet(here, ply, known.mv, (130 * depth - 71).min(1043));
                }
                // The opponent's early quiet move has been refuted.
                if let Some(square) = last_square
                    && last.move_count <= 4
                    && !last_was_capture
                {
                    self.learn_follow(here - 1, self.place_on(square), -2142);
                }
            }
            return known.score;
        }
        if (known.mv == Move::NONE || main) && !root && can_declare_win(&self.base.position) {
            return MATE - ply as i32;
        }

        // 2. What does the network say, corrected by what we have learned?
        let correction = self.correction(here);
        let mut improving = false;
        let mut raw = known.evaluation; // stays unknown when in check
        // What we expect here: the evaluation, or something better from the table.
        let mut expected;
        if in_check {
            self.frames[here].evaluation = self.frames[here - 2].evaluation;
        } else {
            if complete {
                raw = self.evaluate(&known);
                let corrected = (raw + correction / 131_072).clamp(-MAX_EVALUATION, MAX_EVALUATION);
                self.frames[here].evaluation = corrected;
                expected = corrected;
                if !hit {
                    let visited =
                        Known { depth: VISITED_ONLY, main_line, evaluation: raw, ..Known::NOTHING };
                    self.store(visited, ply);
                } else if known.proves(corrected + 1, known.score > corrected) {
                    expected = known.score;
                }
            } else {
                expected = self.frames[here].evaluation;
            }
            let evaluation = self.frames[here].evaluation;

            // The last move is good if our position is worse now than it was.
            if let Some(square) = last_square
                && !last.in_check
                && !last_was_capture
            {
                let change = (-(last.evaluation + evaluation)).clamp(-214, 171) + 60;
                self.memory.add_quiet(us.other(), last.played, change * 10);
                let piece = self.base.position.piece_on(square).expect("the moved piece");
                if !hit && piece.kind != Kind::Pawn && !last.played.is_promotion() {
                    let shape = self.frames[here].shape;
                    self.memory.add_pawns(&shape, self.place_on(square), change * 12);
                }
            }
            improving = evaluation > self.frames[here - 2].evaluation;
            let opponent_worse = evaluation > -last.evaluation;

            // The last move was shortened a lot. Was that right?
            if last_shortened >= policy.hindsight_deeper && !opponent_worse {
                depth += 1;
            }
            if last_shortened >= policy.hindsight_shallower
                && depth >= 2
                && evaluation + last.evaluation > policy.hindsight_margin
            {
                depth -= 1;
            }

            // 3. Far behind: only captures can help ("razoring").
            let behind = policy.behind_base + policy.behind_per_depth * depth * depth;
            if !main && expected < alpha - behind {
                return self.quiescence(false, alpha, beta, ply);
            }

            // 4. Far ahead: the opponent will not allow this position.
            let per_move = (policy.ahead_per_move - policy.ahead_new * !hit as i32).max(0);
            let bonus = policy.ahead_improving * improving as i32
                + policy.ahead_opponent_worse * opponent_worse as i32;
            let margin = per_move * depth - bonus * per_move / 1024 + correction.abs() / 180_600;
            if !main_line
                && depth <= policy.ahead_max_depth
                && expected >= beta
                && expected - margin >= beta
                && (known.mv == Move::NONE || known_is_capture)
                && !is_loss(beta)
                && !is_win(expected)
            {
                return (2 * beta + expected) / 3;
            }

            // 5. Good enough even after passing ("null move").
            let least = beta + policy.pass_margin
                - policy.pass_per_move * depth
                - policy.pass_improving * improving as i32;
            if cut && evaluation >= least && complete && !is_loss(beta) {
                self.pass(ply);
                let deep = depth - (policy.pass_reduction + depth / policy.pass_depth_divisor);
                let score = -self.node(Node::Test, -beta, -beta + 1, deep, ply + 1, false);
                self.undo();
                if self.base.stopped {
                    return 0;
                }
                if score >= beta && !is_win(score) {
                    return score;
                }
            }
            improving |= evaluation >= beta;

            // 6. Without a move from the table, the order is poor, and a deep
            // search is a waste. It will be better prepared next time.
            if !self.frames[here].follows_best_line
                && !all
                && depth >= policy.unknown_min_depth
                && known.mv == Move::NONE
                && last_shortened <= 3
            {
                depth -= 1;
            }
        }
        let tactics = Tactics::new(&self.base.position);
        let shape = self.frames[here].shape;
        let evaluation = self.frames[here].evaluation;

        // 7. A capture that wins a lot even in a shallow search will also do so
        // in a deep one ("ProbCut").
        let goal = beta + policy.proof_margin - policy.proof_improving * improving as i32;
        if !in_check
            && depth >= policy.proof_min_depth
            && !is_decisive(beta)
            && !(known.has_score() && known.score < goal)
        {
            let mut picker = Picker::winning(&self.base.position, known.mv, goal - evaluation);
            while let Some(mv) = picker.next(self.sight(&tactics, &shape)) {
                if mv == excluded {
                    continue;
                }
                self.play(mv, None, ply);
                let mut score = -self.quiescence(false, -goal, -goal + 1, ply + 1);
                let short = depth - policy.proof_reduction;
                if score >= goal && short > 0 {
                    score = -self.node(Node::Test, -goal, -goal + 1, short, ply + 1, !cut);
                }
                self.undo();
                if self.base.stopped {
                    return 0;
                }
                if score >= goal {
                    let (depth, bound) = ((short + 1).max(0), Bound::Lower);
                    let winning = Known { mv, score, depth, bound, main_line, evaluation: raw };
                    self.store(winning, ply);
                    if !is_decisive(score) {
                        return score - (goal - beta);
                    }
                }
            }
        }
        let goal = beta + policy.proof_known;
        if known.at_least()
            && known.depth >= depth - 4
            && known.score >= goal
            && !is_decisive(beta)
            && known.has_score()
            && !is_decisive(known.score)
        {
            return goal;
        }

        // 8. Try the moves.
        let follow = [1, 2, 3, 4, 6].map(|back| self.frames[here - back].follow);
        let mut picker = Picker::all(&self.base.position, known.mv, ply, follow);
        let mut best = -INFINITE;
        let mut best_move = Move::NONE;
        let mut count = 0;
        let (mut quiets, mut captures) = (Tried::default(), Tried::default());
        while let Some(mv) = picker.next(self.sight(&tactics, &shape)) {
            if mv == excluded {
                continue;
            }
            count += 1;
            self.frames[here].move_count = count;
            if main {
                self.base.lines[ply + 1].clear();
            }
            let position = &self.base.position;
            let victim = position.piece_on(mv.to()).map(|piece| piece.kind);
            let capture = victim.is_some();
            let kind = placed_kind(position, mv);
            let to = place(us, kind, mv.to());
            let gives_check = tactics.gives_check(position, mv, kind);
            let mut new_depth = depth - 1;
            let mut less = self.reduction(improving, depth, count, beta - alpha);
            if self.frames[here].main_line {
                less += policy.less_line_skip;
            }

            // 8a. Skip what is probably useless, judged by the depth that the
            // move would really get.
            if !root && !is_loss(best) {
                // In hundredths of a move, to allow small changes.
                let enough =
                    100 * policy.late_moves_base + policy.late_moves_per_depth * depth * depth;
                if count >= enough / (100 * (2 - improving as i32)) {
                    picker.skip_quiets = true;
                }
                let mut short = new_depth - less / ONE_MOVE;
                if capture || gives_check {
                    let past = self.memory.capture(to, victim);
                    let hope = evaluation
                        + victim.map_or(0, value)
                        + policy.capture_base
                        + policy.capture_per_move * short
                        + policy.capture_history * past / 1024;
                    if !gives_check && short <= policy.capture_max_depth && hope <= alpha {
                        continue;
                    }
                    let margin =
                        policy.capture_loss * depth + past * policy.capture_loss_history / 1024;
                    let margin = margin.max(0);
                    if alpha >= 0 && !tactics.exchange_gains(position, mv, -margin) {
                        continue;
                    }
                } else if !self.frames[here].follows_best_line || !main {
                    let mut past = self.memory.follow(follow[0], to)
                        + self.memory.follow(follow[1], to)
                        + self.memory.pawns(&shape, to);
                    if past < -policy.bad_history * depth {
                        continue;
                    }
                    past += 71 * self.memory.quiet(us, mv) / 32;
                    short += past / policy.history_depth;
                    let hope = evaluation
                        + policy.futility_base
                        + policy.futility_no_move * (best_move == Move::NONE) as i32
                        + policy.futility_per_move * short
                        + policy.futility_above * (evaluation > alpha) as i32;
                    if !in_check && short <= policy.futility_max_depth && hope <= alpha {
                        if best <= hope && !is_decisive(best) && !is_win(hope) {
                            best = hope;
                        }
                        continue;
                    }
                    let short = short.max(0);
                    if !tactics.exchange_gains(position, mv, -policy.quiet_loss * short * short) {
                        continue;
                    }
                }
            }

            // 8b. Is the move from the table much better than all the others?
            // Then the game depends on it, so search it more deeply.
            let mut deeper = 0;
            if !root
                && mv == known.mv
                && complete
                && depth >= policy.single_min_depth + main_line as i32
                && known.has_score()
                && !is_decisive(known.score)
                && known.at_least()
                && known.depth >= depth - policy.single_known_depth
                && !self.is_shuffling(mv, capture, here, ply)
            {
                let once = (main_line && !main) as i32;
                let margin = (policy.single_margin + policy.single_margin_line * once) * depth / 55;
                let goal = known.score - margin;
                self.frames[here].excluded = mv;
                let others = self.node(Node::Test, goal - 1, goal, new_depth / 2, ply, cut);
                self.frames[here].excluded = Move::NONE;
                if self.base.stopped {
                    return 0;
                }
                if others < goal {
                    let far = (ply as i32 > self.base.root_depth) as i32;
                    let doubt = correction.abs() / 210_590;
                    let quiet = !known_is_capture as i32;
                    let twice = policy.single_twice + policy.single_twice_line * main as i32
                        - policy.single_twice_quiet * quiet
                        - doubt
                        - 906 * self.memory.table_move() / 116_517
                        - 44 * far;
                    let thrice = policy.single_thrice + policy.single_thrice_line * main as i32
                        - policy.single_thrice_quiet * quiet
                        + 92 * main_line as i32
                        - doubt
                        - 45 * far;
                    deeper = 1 + (others < goal - twice) as i32 + (others < goal - thrice) as i32;
                    depth += 1;
                } else if others >= beta && !is_decisive(others) {
                    // Even without this move, the position is too good.
                    self.memory.add_table_move((-424 - 107 * depth).max(-3375));
                    return others;
                } else if known.score >= beta {
                    deeper = -policy.single_not_needed;
                } else if cut {
                    deeper = -policy.single_not_expected;
                }
            }

            // 8c. How much is the move shortened?
            self.play(mv, Some(gives_check), ply);
            new_depth += deeper;
            if self.frames[here].main_line {
                let deep = policy.less_line_deep + policy.less_line_deep_expected * cut as i32;
                less -= policy.less_line
                    + policy.less_line_now * main as i32
                    + policy.less_line_good * (known.score > alpha) as i32
                    + deep * (known.depth >= depth) as i32;
            }
            less += policy.less_search - policy.less_per_move * count - correction.abs() / 25_600;
            if cut {
                less += policy.less_expected
                    + policy.less_expected_new * (known.mv == Move::NONE) as i32;
            }
            if known_is_capture {
                less += policy.less_after_capture;
            }
            let cuts = self.frames[here + 1].cuts;
            if cuts > 1 {
                less += policy.less_cuts
                    + policy.less_many_cuts * (cuts > 2) as i32
                    + policy.less_cuts_all * all as i32;
            }
            if mv == known.mv {
                less -= policy.less_known_move;
            }
            let past = match victim {
                Some(kind) => {
                    policy.less_victim * value(kind) / 128 + self.memory.capture(to, victim)
                }
                None => {
                    2 * self.memory.quiet(us, mv)
                        + self.memory.follow(follow[0], to)
                        + self.memory.follow(follow[1], to)
                }
            };
            self.frames[here].past = past;
            less -= past * policy.less_history / 4096;
            if all {
                less += less * policy.less_all / (256 * depth + 260);
            }

            // 8d. Search it: first short and with the smallest window, then
            // more carefully if it turns out well.
            let mut score = 0;
            if depth >= 2 && count > 1 {
                let most = new_depth + policy.less_max_extra;
                let short = (new_depth - less / ONE_MOVE).min(most).max(1) + main as i32;
                self.frames[here].shortened = new_depth - short;
                score = -self.node(Node::Test, -alpha - 1, -alpha, short, ply + 1, true);
                self.frames[here].shortened = 0;
                if score > alpha {
                    new_depth += (short < new_depth && score > best + policy.again_deeper) as i32;
                    new_depth -= (score < best + policy.again_shallower) as i32;
                    if new_depth > short {
                        score =
                            -self.node(Node::Test, -alpha - 1, -alpha, new_depth, ply + 1, !cut);
                    }
                    self.learn_follow(here, to, 1426);
                }
            } else if !main || count > 1 {
                if known.mv == Move::NONE {
                    less += policy.less_first_new;
                }
                let short = new_depth
                    - (less > policy.less_step_one) as i32
                    - (less > policy.less_step_two && new_depth > 2) as i32;
                score = -self.node(Node::Test, -alpha - 1, -alpha, short, ply + 1, !cut);
            }
            if main && (count == 1 || score > alpha) {
                let decided = known.has_score() && is_decisive(known.score) && known.depth > 0;
                if mv == known.mv && (decided || known.depth > 1) {
                    new_depth = new_depth.max(1); // not into the quiescence search yet
                }
                score = -self.node(Node::Main, -beta, -alpha, new_depth, ply + 1, false);
            }
            self.undo();
            if self.base.stopped {
                return 0;
            }
            if root {
                self.note_root_move(mv, score, count == 1 || score > alpha);
            }

            // 8e. Is it the best so far? Now and then, a move that is equally
            // good may replace the best one.
            let equal = score == best
                && ply as i32 + 2 >= self.base.root_depth
                && self.base.nodes & 14 == 0
                && !is_win(score.abs() + 1);
            if score + equal as i32 > best {
                best = score;
                if score + equal as i32 > alpha {
                    best_move = mv;
                    if main {
                        self.base.remember_line(mv, ply);
                    }
                    if score >= beta {
                        self.frames[here].cuts += (deeper < 2 || main) as i32;
                        break;
                    }
                    // We have a good move. The others get less.
                    if depth > 2 && depth < 14 && !is_decisive(score) {
                        depth = (depth - policy.success_reduction).max(1);
                    }
                    alpha = score;
                }
            }
            if mv != best_move && count <= 32 {
                if capture { captures.push(mv) } else { quiets.push(mv) }
            }
        }

        // 9. Learn from the result.
        if best >= beta && !is_decisive(best) && !is_decisive(alpha) {
            best = (best * depth + beta) / (depth + 1);
        }
        if count == 0 {
            best = if complete { -MATE + ply as i32 } else { alpha };
        } else if best_move != Move::NONE {
            self.learn_moves(here, ply, best_move, &quiets, &captures, depth, known.mv);
            if !main {
                self.memory.add_table_move(if best_move == known.mv { 805 } else { -787 });
            }
        } else if let Some(square) = last_square {
            self.praise_last_move(here, square, best, depth);
        }
        if best <= alpha && last.main_line {
            self.frames[here].main_line = true;
        }
        if complete {
            let bound = if best >= beta {
                Bound::Lower
            } else if main && best_move != Move::NONE {
                Bound::Exact
            } else {
                Bound::Upper
            };
            let depth = if count > 0 { depth } else { (depth + 6).min(MAX_PLY as i32 - 1) };
            let main_line = self.frames[here].main_line;
            let (mv, score, evaluation) = (best_move, best, raw);
            self.store(Known { mv, score, depth, bound, main_line, evaluation }, ply);
        }
        let best_is_capture =
            best_move != Move::NONE && self.base.position.piece_on(best_move.to()).is_some();
        if !in_check && !best_is_capture && (best > evaluation) == (best_move != Move::NONE) {
            let weight = if best_move != Move::NONE { 12 } else { 17 };
            let limit = CORRECTION_LIMIT / 4;
            let bonus = ((best - evaluation) * depth * weight / 128).clamp(-limit, limit);
            let last = self.last_for_correction(here);
            self.memory.learn_correction(us, &shape, last, 1069 * bonus / 1024);
        }
        best
    }

    fn sight<'b>(&'b self, tactics: &'b Tactics, shape: &'b Shape) -> Sight<'b> {
        let (position, memory, policy) = (&self.base.position, &self.memory, self.policy);
        Sight { position, memory, policy, tactics, shape }
    }

    /// The index of the piece on a square.
    fn place_on(&self, square: Square) -> usize {
        let piece = self.base.position.piece_on(square).expect("the piece that moved last");
        place(piece.color, piece.kind, square)
    }

    /// By how much to shorten a move, before looking at the move itself. In
    /// parts of [`ONE_MOVE`].
    fn reduction(&self, improving: bool, depth: i32, count: i32, width: i32) -> i32 {
        let scale = self.logs[depth as usize] * self.logs[count as usize];
        let worse = if improving { 0 } else { scale * self.policy.less_not_improving / 512 };
        scale - width * self.policy.less_window / self.root_width + worse + self.policy.less_base
    }

    /// Does a piece only move to and fro? Such lines need no extra depth.
    fn is_shuffling(&self, mv: Move, capture: bool, here: usize, ply: usize) -> bool {
        if capture || ply < 18 || self.visits.last().expect("here").since_pass <= 6 {
            return false;
        }
        let (second, fourth) = (self.frames[here - 2].played, self.frames[here - 4].played);
        if second == Move::NONE || fourth == Move::NONE {
            return false;
        }
        mv.from() == Some(second.to()) && second.from() == Some(fourth.to())
    }

    fn note_root_move(&mut self, mv: Move, score: i32, new_best: bool) {
        let root = self.root_moves.iter_mut().find(|root| root.mv == mv).expect("a legal move");
        let square = score as i64 * score.abs() as i64;
        if root.average == -INFINITE {
            (root.average, root.average_of_squares) = (score, square);
        } else {
            root.average = (score + root.average) / 2;
            root.average_of_squares = (square + root.average_of_squares) / 2;
        }
        root.score = if new_best { score } else { -INFINITE };
        if new_best {
            let mut line = vec![mv];
            line.extend_from_slice(&self.base.lines[1]);
            self.so_far = Some((score, line));
        }
    }

    /// A move that takes nothing was good (or bad) here.
    fn learn_quiet(&mut self, here: usize, ply: usize, mv: Move, bonus: i32) {
        let position = &self.base.position;
        let us = position.side_to_move();
        let to = place(us, placed_kind(position, mv), mv.to());
        self.memory.add_quiet(us, mv, bonus);
        if ply < NEAR_ROOT {
            self.memory.add_near_root(ply, mv, bonus * 761 / 1024);
        }
        self.learn_follow(here, to, bonus * 955 / 1024);
        let weight = if bonus > 0 { 850 } else { 550 };
        let shape = self.frames[here].shape;
        self.memory.add_pawns(&shape, to, bonus * weight / 1024);
    }

    /// The same, seen as an answer to the moves before.
    fn learn_follow(&mut self, here: usize, to: usize, bonus: i32) {
        for (back, weight) in [(1, 1157), (2, 648), (3, 288), (4, 576), (5, 140), (6, 441)] {
            if self.frames[here].in_check && back > 2 {
                break;
            }
            // Before the root there is nothing to learn about.
            let Some(before) = here.checked_sub(back).map(|index| self.frames[index]) else {
                break;
            };
            if before.played != Move::NONE {
                let bonus = bonus * weight / 1024 + 88 * (back < 2) as i32;
                self.memory.add_follow(before.follow, to, bonus);
            }
        }
    }

    /// The best move gets a bonus, those tried before it the opposite.
    #[allow(clippy::too_many_arguments)]
    fn learn_moves(
        &mut self,
        here: usize,
        ply: usize,
        best: Move,
        quiets: &Tried,
        captures: &Tried,
        depth: i32,
        known: Move,
    ) {
        let last = self.frames[here - 1];
        let policy = self.policy;
        let bonus = (policy.learn_good * depth - 77).min(policy.learn_good_max)
            + 353 * (best == known) as i32
            + last.past / 32;
        let malus = (policy.learn_bad * depth - 204).min(policy.learn_bad_max);
        match self.capture_entry(best) {
            Some((place, victim)) => {
                self.memory.add_capture(place, victim, bonus * 1286 / 1024);
            }
            None => {
                self.learn_quiet(here, ply, best, bonus * 806 / 1024);
                let mut malus = malus * 1113 / 1024;
                for &mv in &quiets.moves {
                    malus = malus * 977 / 1024;
                    self.learn_quiet(here, ply, mv, -malus);
                }
            }
        }
        // The opponent's first choice was refuted.
        if last.played != Move::NONE
            && last.move_count == 1 + last.known as i32
            && last.captured.is_none()
        {
            let place = self.place_on(last.played.to());
            self.learn_follow(here - 1, place, -malus * 616 / 1024);
        }
        for &mv in &captures.moves {
            let (place, victim) = self.capture_entry(mv).expect("a capture");
            self.memory.add_capture(place, victim, -malus * 1559 / 1024);
        }
    }

    fn capture_entry(&self, mv: Move) -> Option<(usize, Kind)> {
        let position = &self.base.position;
        let victim = position.piece_on(mv.to())?.kind;
        Some((place(position.side_to_move(), placed_kind(position, mv), mv.to()), victim))
    }

    /// No move was good enough here, so the opponent's last move was a good one.
    fn praise_last_move(&mut self, here: usize, square: Square, best: i32, depth: i32) {
        let last = self.frames[here - 1];
        let frame = self.frames[here];
        let place = self.place_on(square);
        if let Some(victim) = last.captured {
            self.memory.add_capture(place, victim, 1018);
            return;
        }
        let mut scale = -232 - last.past / 108 + (59 * depth).min(454);
        scale += 169 * (last.move_count > 8) as i32;
        scale += 145 * (!frame.in_check && best <= frame.evaluation - 110) as i32;
        scale += 154 * (!last.in_check && best <= -last.evaluation - 73) as i32;
        let bonus = (135 * depth - 80).min(1400) * scale.max(0);
        self.learn_follow(here - 1, place, bonus * 221 / 16_384);
        let them = self.base.position.side_to_move().other();
        self.memory.add_quiet(them, last.played, bonus * 235 / 32_768);
        let kind = self.base.position.piece_on(square).expect("the moved piece").kind;
        if kind != Kind::Pawn && !last.played.is_promotion() {
            self.memory.add_pawns(&frame.shape, place, bonus * 290 / 8192);
        }
    }

    /// Follow captures until the position is quiet.
    fn quiescence(&mut self, main: bool, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if main {
            self.base.lines[ply].clear();
        }
        if self.base.stopped {
            return 0;
        }
        let here = ply + BEFORE_ROOT;
        let in_check = self.base.position.in_check();
        self.frames[here].in_check = in_check;
        if let Some(score) = self.repetition(ply) {
            return score;
        }
        if ply >= MAX_PLY {
            return self.draw();
        }
        let found = self.known(ply);
        let hit = found.is_some();
        let known = found.unwrap_or(Known::NOTHING);
        self.frames[here].known = hit;
        if !main && known.depth >= QUIESCENCE_DEPTH && known.proves(beta, known.score >= beta) {
            return known.score;
        }

        let mut best = -INFINITE;
        let mut base = -INFINITE;
        let mut raw = NO_EVALUATION;
        if !in_check {
            raw = self.evaluate(&known);
            let correction = self.correction(here);
            let evaluation = (raw + correction / 131_072).clamp(-MAX_EVALUATION, MAX_EVALUATION);
            self.frames[here].evaluation = evaluation;
            best = evaluation;
            if !is_decisive(known.score) && known.proves(evaluation + 1, known.score > evaluation) {
                best = known.score;
            }
            // We need not capture anything, so the evaluation is what we have.
            if best >= beta {
                if !is_decisive(best) {
                    best = (best + beta) / 2;
                }
                if !hit {
                    let (score, depth, bound) = (best, VISITED_ONLY, Bound::Lower);
                    let enough = Known { score, depth, bound, evaluation: raw, ..Known::NOTHING };
                    self.store(enough, ply);
                }
                return best;
            }
            alpha = alpha.max(best);
            base = evaluation + self.policy.quiet_hope;
        }

        let tactics = Tactics::new(&self.base.position);
        let shape = self.frames[here].shape;
        let last = self.frames[here - 1];
        let last_square = (last.played != Move::NONE).then(|| last.played.to());
        let mut picker = Picker::tactical(&self.base.position, known.mv, last.follow);
        let mut best_move = Move::NONE;
        let mut count = 0;
        while let Some(mv) = picker.next(self.sight(&tactics, &shape)) {
            let position = &self.base.position;
            let victim = position.piece_on(mv.to()).map(|piece| piece.kind);
            let gives_check = tactics.gives_check(position, mv, placed_kind(position, mv));
            count += 1;
            if !is_loss(best) {
                // Checks and taking back are always worth a look. Of the
                // others, a few are enough.
                if !gives_check && Some(mv.to()) != last_square && !is_loss(base) {
                    if count > self.policy.quiet_moves {
                        continue;
                    }
                    let hope = base + victim.map_or(0, value);
                    if hope <= alpha {
                        best = best.max(hope);
                        continue;
                    }
                    if !tactics.exchange_gains(position, mv, alpha - base) {
                        best = best.max(alpha.min(base));
                        continue;
                    }
                }
                if victim.is_none()
                    || !tactics.exchange_gains(position, mv, -self.policy.quiet_max_loss)
                {
                    continue;
                }
            }
            if main {
                self.base.lines[ply + 1].clear();
            }
            self.play(mv, Some(gives_check), ply);
            let score = -self.quiescence(main, -beta, -alpha, ply + 1);
            self.undo();
            if self.base.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = mv;
                    if main {
                        self.base.remember_line(mv, ply);
                    }
                    if score >= beta {
                        break;
                    }
                    alpha = score;
                }
            }
        }
        if in_check && count == 0 {
            return -MATE + ply as i32; // mated
        }
        if !is_decisive(best) && best > beta {
            best = (best + beta) / 2;
        }
        let bound = if best >= beta { Bound::Lower } else { Bound::Upper };
        let result = Known {
            mv: best_move,
            score: best,
            depth: QUIESCENCE_DEPTH,
            bound,
            main_line: hit && known.main_line,
            evaluation: raw,
        };
        self.store(result, ply);
        best
    }
}

impl Visit {
    /// The current position, after those in `earlier`.
    fn new(position: &Position, earlier: &[Visit], passed: bool) -> Visit {
        /// Repetitions further back are too rare to look for.
        const FARTHEST: usize = 16;

        let us = position.side_to_move();
        let hand = |color: Color| -> [u8; Kind::HAND_COUNT] {
            std::array::from_fn(|index| position.hand(color, Kind::ALL[index]) as u8)
        };
        let mut board = position.key();
        for color in Color::ALL {
            for (index, count) in hand(color).into_iter().enumerate() {
                board ^= zobrist::hand(color, Kind::ALL[index], count as usize);
            }
        }
        let since_pass = match earlier.last() {
            Some(last) if !passed => last.since_pass + 1,
            _ => 0,
        };
        let mut visit = Visit { board, hand: hand(us), since_pass, times: 0, repeats: None };
        for distance in (4..=since_pass.min(FARTHEST)).step_by(2) {
            let before = &earlier[earlier.len() - distance];
            if before.board != board {
                continue;
            }
            if before.hand == visit.hand {
                visit.times = before.times + 1;
                let always_checked = |color: Color| {
                    position.state().check_run[color as usize] as usize >= distance / 2
                };
                let score = if always_checked(us) {
                    -REPETITION_WIN
                } else if always_checked(us.other()) {
                    REPETITION_WIN
                } else {
                    0
                };
                visit.repeats = Some((distance, score));
                break;
            }
            // With the same board, more in our hand means less in theirs.
            let pairs = || visit.hand.iter().zip(&before.hand);
            if pairs().all(|(now, then)| now >= then) {
                visit.repeats = Some((distance, SUPERIOR));
                break;
            }
            if pairs().all(|(now, then)| now <= then) {
                visit.repeats = Some((distance, -SUPERIOR));
                break;
            }
        }
        visit
    }
}

/// All positions of the game so far, ending with the current one.
fn visits_of_game(position: &Position) -> Vec<Visit> {
    let mut position = position.clone();
    let mut moves = Vec::new();
    while position.last_move() != Move::NONE {
        moves.push(position.last_move());
        position.undo();
    }
    let mut visits = vec![Visit::new(&position, &[], true)];
    for mv in moves.into_iter().rev() {
        position.play(mv);
        visits.push(Visit::new(&position, &visits, false));
    }
    visits
}

/// Decisive scores must be told apart from evaluations, and mates from both.
const _: () = assert!(REPETITION_WIN > MAX_EVALUATION && MATE_LIMIT > REPETITION_WIN);

#[cfg(test)]
mod tests {
    use super::*;

    /// The last visit after a game from this position.
    fn after(start: &str, moves: &str) -> (Position, Visit) {
        let text = format!("{start} moves {moves}");
        let position = Position::from_usi(&text).unwrap();
        let last = *visits_of_game(&position).last().unwrap();
        (position, last)
    }

    #[test]
    fn recognizes_repetitions() {
        let there_and_back = "2h3h 8b7b 3h2h 7b8b";
        let (_, visit) = after("startpos", there_and_back);
        assert_eq!((visit.repeats, visit.times), (Some((4, 0)), 1));
        let (_, visit) = after("startpos", &[there_and_back; 3].join(" "));
        assert_eq!((visit.repeats, visit.times), (Some((4, 0)), 3));
        let (_, visit) = after("startpos", "2h3h 8b7b 3h2h");
        assert!(visit.repeats.is_none());
    }

    #[test]
    fn giving_check_forever_loses() {
        // The rook checks from two squares, the king goes to and fro.
        let start = "sfen 4k4/9/9/9/9/9/9/3R5/K8 b - 1";
        let (position, visit) = after(start, "6h5h 5a4a 5h4h 4a5a 4h5h");
        assert_eq!(position.side_to_move(), Color::White);
        assert_eq!(visit.repeats, Some((4, REPETITION_WIN)));
    }

    /// The board is the same as four moves before, but a pawn has changed hands.
    #[test]
    fn more_in_hand_is_nearly_a_win() {
        // White drops a pawn in front of the rook, and Black takes it.
        let start = "sfen 4k4/9/9/9/9/9/9/7R1/4K4 b p 1";
        let (position, visit) = after(start, "2h2g P*2f 2g2f 5a4a 2f2h 4a5a");
        assert_eq!(position.side_to_move(), Color::Black);
        // The first position was six moves ago.
        assert_eq!(visit.repeats, Some((6, SUPERIOR)));
        let (_, visit) = after(start, "5i4i 5a4a 4i5i P*2g 2h2g 4a5a 2g2h");
        assert_eq!(visit.repeats, None, "another player to move");
    }

    #[test]
    fn known_scores_prove_only_their_side() {
        let known = |score, bound| Known { score, bound, ..Known::NOTHING };
        assert!(known(50, Bound::Lower).proves(50, true));
        assert!(!known(49, Bound::Lower).proves(50, true));
        assert!(!known(80, Bound::Upper).proves(50, true));
        assert!(known(20, Bound::Upper).proves(50, false));
        assert!(!known(20, Bound::Lower).proves(50, false));
        assert!(known(80, Bound::Exact).proves(50, true));
        assert!(!Known::NOTHING.proves(50, true) && !Known::NOTHING.proves(50, false));
    }
}
