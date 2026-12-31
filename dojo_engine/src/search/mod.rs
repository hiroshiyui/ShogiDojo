//! Looking ahead: which move is best?
//!
//! ## The idea
//!
//! **Negamax.** My best move is the one after which the opponent's best reply
//! is worst for them. A position's score is therefore the highest of
//! `-score(position after the move)` over all moves. At the end of each line
//! the NNUE says who is better.
//!
//! **Alpha-beta.** Suppose I already have a move worth +100. If the opponent
//! has a reply to my next candidate that leaves me with less, I need not know
//! *how much* less. `alpha` is what I have already, `beta` what the opponent
//! allows; a score outside this window cannot change the result, so the rest
//! can be skipped.
//!
//! **Iterative deepening.** Search 1 move deep, then 2, then 3, and so on until
//! the time is up. This costs little, because each round shows which moves to
//! try first in the next one, and there is always a move ready.
//!
//! **Quiescence search** (静止探索). Stopping in the middle of an exchange of
//! pieces would give nonsense. So at the end of a line, captures are followed
//! until the position is quiet.
//!
//! **Selective search.** Alpha-beta never changes the result. To look much
//! deeper, the search also skips what is *probably* useless, see `guess` in
//! `node`, `far_ahead` and `reduction`. Such a technique stays only if it wins a match
//! (`src/bin/dojo_match.rs`).
//!
//! **Several CPU cores.** Every core searches the same position. They do not
//! divide the work, but share the table of known positions: what one has found
//! out saves the others time, and gives them better moves to try first. Small
//! differences in timing are enough to make them look at different lines. This
//! is called "Lazy SMP": much simpler than dividing the work, and strong.
//!
//! **Three profiles.** All this describes our first search, [`Profile::Simple`],
//! which is in this file. A second, much stronger one in [`yaneuraou`] imitates
//! the engine YaneuraOu. It serves two profiles: [`Profile::Yaneuraou`] with the
//! original numbers, and [`Profile::Dojo`] with our own.
//!
//! The other modules: [`policy`] holds the numbers of `dojo` and
//! [`simple_policy`] those of the first search, [`table`] remembers positions,
//! [`ordering`] sorts the moves, [`time`] divides the thinking time, and
//! [`temperature`] sometimes plays a worse move on purpose, as `dojo` does.

pub mod ordering;
pub mod policy;
pub mod simple_policy;
pub mod table;
pub mod temperature;
pub mod time;
pub mod yaneuraou;

use crate::movegen::legal_moves;
use crate::nnue::{Evaluator, Network};
use crate::position::Position;
use crate::rules::{Repetition, can_declare_win, repeats};
use crate::types::Move;
use ordering::{History, Picker, exchange_gains, is_noisy};
use policy::Policy;
use simple_policy::SimplePolicy;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use table::{Bound, Entry, NO_EVALUATION, Table};
use time::Budget;

/// The deepest line that can be searched.
pub const MAX_PLY: usize = 128;

/// Score for giving mate. Mate in n moves is `MATE - n`, so faster is better.
pub const MATE: i32 = 30_000;
/// Scores beyond this mean a forced mate.
pub const MATE_LIMIT: i32 = MATE - MAX_PLY as i32;
/// Score for winning because the opponent may not repeat checks. Below every
/// mate, because the opponent can still deviate.
const REPETITION_WIN: i32 = 28_000;
/// The evaluation is kept below all of these.
const MAX_EVALUATION: i32 = 27_000;
const INFINITE: i32 = 32_000;

/// Which search to use. Both share the rules, the network, the table and the
/// threads; what differs is how they choose the moves to look at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Profile {
    /// The search of [`yaneuraou`], with our own numbers: see [`policy`].
    #[default]
    Dojo,
    /// An imitation of YaneuraOu, with its original numbers.
    Yaneuraou,
    /// Our first search, in this file. Weaker, but the easiest to understand.
    Simple,
}

/// When to stop. Without any limit, the search runs until it is stopped.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    /// For all cores together.
    pub nodes: Option<u64>,
    pub time: Option<Budget>,
    /// CPU cores to use; 0 means 1.
    pub threads: usize,
    pub profile: Profile,
    /// The numbers of the profile `dojo`.
    pub policy: Policy,
    /// The numbers of the profile `simple`.
    pub simple: SimplePolicy,
}

impl Limits {
    /// How loosely the profile plays by itself, in pawns, for
    /// [`temperature::search_loosely`]. Only `dojo` has some randomness.
    pub fn temperature(&self) -> f64 {
        match self.profile {
            Profile::Dojo => self.policy.temperature as f64 / 100.0,
            Profile::Yaneuraou | Profile::Simple => 0.0,
        }
    }

    /// The part of the effort that goes into rating the other moves, in percent.
    fn random_effort(&self) -> u32 {
        match self.profile {
            Profile::Dojo => self.policy.random_effort as u32,
            Profile::Yaneuraou | Profile::Simple => 50,
        }
    }
}

/// What the search has found so far.
#[derive(Clone, Debug)]
pub struct Report {
    pub depth: i32,
    /// For the side to move; about 100 is a pawn. See [`MATE`].
    pub score: i32,
    /// Number of positions searched, by all cores together.
    pub nodes: u64,
    pub time: Duration,
    /// The best play for both sides; starts with the best move.
    pub line: Vec<Move>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    Play(Move),
    /// There is no legal move.
    Resign,
    /// Declare the win by the entering-king rule (入玉宣言).
    DeclareWin,
}

/// Choose a move. `report` is called after every completed depth. Setting
/// `stop` ends the search early.
pub fn search(
    position: &Position,
    network: &Network,
    table: &Table,
    limits: Limits,
    stop: &AtomicBool,
    report: &mut dyn FnMut(&Report),
) -> (Decision, Report) {
    let nothing = Report { depth: 0, score: 0, nodes: 0, time: Duration::ZERO, line: Vec::new() };
    if can_declare_win(position) {
        return (Decision::DeclareWin, Report { score: MATE, ..nothing });
    }
    let moves = legal_moves(position);
    if moves.is_empty() {
        return (Decision::Resign, Report { score: -MATE, ..nothing });
    }
    table.start_search();
    let finished = AtomicBool::new(false);
    let helper_nodes = AtomicU64::new(0);
    let policy = &limits.policy;
    // A "scope" waits for its threads, so they may borrow our variables.
    let best = std::thread::scope(|scope| {
        for number in 1..limits.threads {
            let (finished, helper_nodes) = (&finished, &helper_nodes);
            scope.spawn(move || {
                let limits = limits_of_helper(limits);
                let mut searcher = Searcher::new(position, network, table, limits, finished);
                searcher.team = Team::Helper(helper_nodes);
                let mut style = searcher.styled(limits.profile, policy, number);
                help(&mut *style, number);
                style.finish();
            });
        }
        let mut searcher = Searcher::new(position, network, table, limits, stop);
        searcher.team = Team::Leader(&helper_nodes);
        let mut style = searcher.styled(limits.profile, policy, 0);
        let best = lead(&mut *style, &moves, report);
        finished.store(true, Relaxed);
        style.finish();
        best
    });
    (Decision::Play(best.line[0]), best)
}

/// Only the leader decides when to stop, but all must search alike.
fn limits_of_helper(limits: Limits) -> Limits {
    Limits { profile: limits.profile, simple: limits.simple, ..Limits::default() }
}

/// What a search profile must be able to do.
trait Style<'a> {
    fn base(&mut self) -> &mut Searcher<'a>;

    /// Search `depth` moves from the root and return the score. The best line
    /// is then in `lines[0]`. `previous` is the score of the previous depth.
    fn root(&mut self, previous: i32, depth: i32) -> i32;

    /// The best move of a depth that was interrupted, if it can be trusted.
    fn so_far(&mut self) -> Option<(i32, Vec<Move>)> {
        None
    }

    /// Called once after the search.
    fn finish(self: Box<Self>) {}
}

/// The search of the first core. It alone decides when to stop, and its result
/// is the answer.
fn lead<'a>(style: &mut dyn Style<'a>, moves: &[Move], report: &mut dyn FnMut(&Report)) -> Report {
    let limits = style.base().limits;
    let nothing = Report { depth: 0, score: 0, nodes: 0, time: Duration::ZERO, line: Vec::new() };
    // If time runs out at once, any legal move is better than none.
    let mut best = Report { line: vec![moves[0]], ..nothing };
    let last_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
    for depth in 1..=last_depth {
        let score = style.root(best.score, depth);
        if style.base().stopped {
            // This depth is incomplete, so usually keep the previous result.
            if let Some((score, line)) = style.so_far() {
                best = Report { score, line, ..best };
            }
            break;
        }
        let searcher = style.base();
        best = Report {
            depth,
            score,
            nodes: searcher.all_nodes(),
            time: searcher.start.elapsed(),
            line: searcher.lines[0].clone(),
        };
        report(&best);
        // A mate within the searched depth cannot be improved.
        if score.abs() >= MATE - depth && limits.time.is_some() {
            break;
        }
        if let Some(budget) = limits.time {
            // The next depth usually takes longer than all before together.
            // A fixed time cannot be saved for later, so use all of it.
            let fixed = budget.soft == budget.hard;
            if (!fixed && best.time >= budget.soft / 2) || moves.len() == 1 {
                break;
            }
        }
    }
    let searcher = style.base();
    best.nodes = searcher.all_nodes();
    best.time = searcher.start.elapsed();
    best
}

/// Fill the shared table until the leader has finished. Every second helper
/// starts one move deeper, so that they do not all do the same at first.
fn help<'a>(style: &mut dyn Style<'a>, number: usize) {
    let mut score = 0;
    for depth in 1 + (number % 2) as i32..MAX_PLY as i32 {
        score = style.root(score, depth);
        if style.base().stopped {
            break;
        }
    }
}

/// What a core does with the number of positions it has searched.
#[derive(Clone, Copy)]
enum Team<'a> {
    Alone,
    /// Adds the positions of the helpers to its own.
    Leader(&'a AtomicU64),
    /// Reports its positions to the leader.
    Helper(&'a AtomicU64),
}

/// Positions between two looks at the clock and at the other cores.
const CHECK_EVERY: u64 = 1024;

struct Searcher<'a> {
    position: Position,
    evaluator: Evaluator<'a>,
    table: &'a Table,
    history: History,
    /// The best line found from each distance to the root.
    lines: Vec<Vec<Move>>,
    /// The move to leave out at each distance from the root, or `Move::NONE`.
    excluded: Vec<Move>,
    /// The depth of the current search from the root.
    root_depth: i32,
    /// The evaluation at each distance from the root; `-INFINITE` when in check.
    evaluations: Vec<i32>,
    /// Positions searched by this core.
    nodes: u64,
    /// Positions searched by the helpers, when we last looked.
    helper_nodes: u64,
    team: Team<'a>,
    start: Instant,
    limits: Limits,
    /// The numbers of this search, the profile `simple`.
    policy: SimplePolicy,
    stop: &'a AtomicBool,
    stopped: bool,
    /// Skip what is probably useless. Tests switch this off, to compare with a
    /// search that skips nothing.
    selective: bool,
}

impl<'a> Searcher<'a> {
    fn new(
        position: &Position,
        network: &'a Network,
        table: &'a Table,
        limits: Limits,
        stop: &'a AtomicBool,
    ) -> Searcher<'a> {
        Searcher {
            position: position.clone(),
            evaluator: Evaluator::new(network),
            table,
            history: History::new(MAX_PLY + 1, limits.simple),
            lines: vec![Vec::new(); MAX_PLY + 2],
            excluded: vec![Move::NONE; MAX_PLY + 2],
            root_depth: 0,
            evaluations: vec![-INFINITE; MAX_PLY + 2],
            nodes: 0,
            helper_nodes: 0,
            team: Team::Alone,
            start: Instant::now(),
            limits,
            policy: limits.simple,
            stop,
            stopped: false,
            selective: true,
        }
    }

    /// This searcher with the search of a profile. `number` is 0 for the leader.
    /// `policy` holds the numbers for the profile `dojo`.
    fn styled(
        self,
        profile: Profile,
        policy: &'a Policy,
        number: usize,
    ) -> Box<dyn Style<'a> + 'a> {
        match profile {
            Profile::Simple => Box::new(self),
            Profile::Dojo => Box::new(yaneuraou::Imitation::new(self, policy, number)),
            Profile::Yaneuraou => {
                Box::new(yaneuraou::Imitation::new(self, &yaneuraou::NUMBERS, number))
            }
        }
    }

    fn all_nodes(&self) -> u64 {
        self.nodes + self.helper_nodes
    }

    fn play(&mut self, mv: Move) {
        self.evaluator.play(&self.position, mv);
        self.position.play(mv);
        self.table.prepare(self.position.key());
    }

    fn undo(&mut self) {
        self.position.undo();
        self.evaluator.undo();
    }

    fn evaluate(&mut self) -> i32 {
        self.evaluator.evaluate(&self.position).clamp(-MAX_EVALUATION, MAX_EVALUATION)
    }

    /// Like `evaluate`, but the table often knows the answer already.
    fn evaluate_known(&mut self, known: Option<Entry>) -> i32 {
        match known {
            Some(entry) if entry.evaluation != NO_EVALUATION => entry.evaluation,
            _ => self.evaluate(),
        }
    }

    /// Count a position, and check now and then whether to stop.
    fn count_node(&mut self) {
        self.nodes += 1;
        if self.limits.nodes.is_some_and(|limit| self.all_nodes() >= limit) {
            self.stopped = true;
        }
        if self.nodes.is_multiple_of(CHECK_EVERY) {
            match self.team {
                Team::Alone => {}
                Team::Leader(nodes) => self.helper_nodes = nodes.load(Relaxed),
                Team::Helper(nodes) => _ = nodes.fetch_add(CHECK_EVERY, Relaxed),
            }
            let late = self.limits.time.is_some_and(|b| self.start.elapsed() >= b.hard);
            if late || self.stop.load(Relaxed) {
                self.stopped = true;
            }
        }
    }

    /// The end of the game by a rule other than mate, if it applies.
    fn result_by_rule(&self, ply: usize) -> Option<i32> {
        if let Some(repetition) = repeats(&self.position) {
            return Some(match repetition {
                Repetition::Draw => 0,
                Repetition::PerpetualCheckBy(loser) if loser == self.position.side_to_move() => {
                    -REPETITION_WIN
                }
                Repetition::PerpetualCheckBy(_) => REPETITION_WIN,
            });
        }
        can_declare_win(&self.position).then_some(MATE - ply as i32)
    }

    /// Search `depth` more moves. `ply` is the distance from the root.
    ///
    /// The result is exact if it lies between `alpha` and `beta`. Otherwise it
    /// only says that the score is at most, or at least, this. When
    /// `self.stopped` is set, the result means nothing.
    fn node(&mut self, mut alpha: i32, mut beta: i32, depth: i32, ply: usize) -> i32 {
        // Many engines search deeper after a check. In Shogi, pieces in hand
        // allow long series of checks, and matches showed that it costs more
        // than it brings.
        if depth <= 0 {
            return self.quiescence(alpha, beta, ply);
        }
        self.lines[ply].clear();
        self.count_node();
        if self.stopped {
            return 0;
        }
        let root = ply == 0;
        let in_check = self.position.in_check();
        if !root {
            if let Some(score) = self.result_by_rule(ply) {
                return score;
            }
            if ply >= MAX_PLY {
                return self.evaluate();
            }
            // A mate closer to the root is already known: nothing here matters.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        // With a window of 1 we only ask "better than alpha, or not?".
        let only_testing = beta - alpha == 1;
        // Usually `Move::NONE`; see `score_of_others`. What we find without one
        // of the moves says little about the position itself, so then neither
        // the table nor the guesses below may be used.
        let excluded = std::mem::replace(&mut self.excluded[ply], Move::NONE);
        let complete = excluded == Move::NONE;
        let key = self.position.key();
        let known = self.table.get(key);
        if let Some(entry) = known.filter(|entry| complete && only_testing && entry.depth >= depth)
            && let Some(score) = decisive_score(entry, alpha, beta, ply)
        {
            return score;
        }

        // Here, a wrong guess does little harm, so guessing is allowed.
        let guess = self.selective && only_testing && !in_check && !root;
        let evaluation = if in_check { -INFINITE } else { self.evaluate_known(known) };
        self.evaluations[ply] = evaluation;
        // Is our position better than at our last turn? Then things go our way
        // and a good result is likely. Otherwise, late moves deserve less time.
        let improving = ply >= 2 && is_improving(self.evaluations[ply - 2], evaluation);
        if guess && complete && beta.abs() < MATE_LIMIT {
            if let Some(score) = self.far_ahead(evaluation, improving, beta, depth, ply) {
                return score;
            }
            if self.stopped {
                return 0;
            }
        }

        let moves = legal_moves(&self.position);
        if moves.is_empty() {
            return -MATE + ply as i32; // mated
        }
        let first = known.map_or(Move::NONE, |entry| entry.mv);

        // Is the best known move much better than all the others? Then the game
        // depends on it, so search it one deeper ("singular extension"). The
        // limit on `ply` keeps long forced lines from growing without end.
        let mut deeper = 0;
        if self.selective
            && complete
            && !root
            && depth >= self.policy.single_min_depth
            && (ply as i32) < 2 * self.root_depth
            && let Some(goal) =
                known.and_then(|entry| singular_goal(&self.policy, entry, depth, ply))
        {
            let others = self.score_of_others(first, goal, depth, ply);
            if self.stopped {
                return 0;
            }
            if others < goal {
                deeper = 1;
            } else if only_testing && goal >= beta {
                // The opposite: several moves are good enough. At least one of
                // them will surely hold, so stop here ("multi-cut").
                return goal;
            }
        }

        let picker = Picker::new(&self.position, &moves, first, &self.history, ply, false);
        let old_alpha = alpha;
        let mut best = -INFINITE;
        let mut best_move = Move::NONE;
        let mut quiet_tried = Vec::new();
        for (number, mv) in picker.enumerate() {
            if mv == excluded {
                continue;
            }
            let quiet = !is_noisy(&self.position, mv);
            // Near the end of the line, skip quiet moves if we are so far behind
            // that they will not help ("futility pruning"), or if many moves
            // have already failed ("late move pruning"). But never while we are
            // being mated: then every move must be tried.
            if guess
                && quiet
                && depth <= self.policy.skip_max_depth
                && best > -MATE_LIMIT
                && (is_late(&self.policy, depth, number)
                    || is_hopeless(&self.policy, evaluation, depth, alpha))
            {
                continue;
            }
            // Must be read before the move is played.
            let past = if quiet { self.history.score(&self.position, mv) } else { 0 };
            self.play(mv);
            let mut score;
            if best_move == Move::NONE {
                let more = if mv == first { deeper } else { 0 };
                score = -self.node(-beta, -alpha, depth - 1 + more, ply + 1);
            } else {
                // We expect the first move to be the best. Checking only
                // whether this one is better is much cheaper than its score.
                // Late moves are rarely good, so look at them less deeply at
                // first, and properly only if they surprise us ("late move
                // reductions"). How well a move did elsewhere decides how much
                // less.
                let checks = in_check || self.position.in_check();
                let late =
                    depth >= self.policy.late_min_depth && number as i32 >= self.policy.late_after;
                let less = if self.selective && quiet && !checks && late {
                    reduction(&self.policy, depth, number, past, improving)
                } else {
                    0
                };
                score = -self.node(-alpha - 1, -alpha, depth - 1 - less, ply + 1);
                if less > 0 && score > alpha {
                    score = -self.node(-alpha - 1, -alpha, depth - 1, ply + 1);
                }
                if score > alpha && score < beta {
                    score = -self.node(-beta, -alpha, depth - 1, ply + 1);
                }
            }
            self.undo();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                best_move = mv;
            }
            if score > alpha {
                alpha = score;
                self.remember_line(mv, ply);
            }
            if alpha >= beta {
                if quiet {
                    self.history.reward(&self.position, mv, &quiet_tried, depth, ply);
                }
                break;
            }
            if quiet {
                quiet_tried.push(mv);
            }
        }
        if !complete {
            // Without any other move, nothing reaches the goal.
            return if best_move == Move::NONE { old_alpha } else { best };
        }
        self.store(best_move, best, depth, old_alpha, beta, evaluation, ply);
        best
    }

    /// Do the moves other than `best` reach `goal`? If so, returns at least
    /// `goal`, otherwise less. A search of half the depth is enough to tell.
    fn score_of_others(&mut self, best: Move, goal: i32, depth: i32, ply: usize) -> i32 {
        self.excluded[ply] = best;
        let score = self.node(goal - 1, goal, (depth - 1) / 2, ply);
        self.excluded[ply] = Move::NONE;
        self.lines[ply].clear();
        score
    }

    /// Remember the result of searching this position with this window, and its
    /// evaluation (`-INFINITE` when in check).
    #[allow(clippy::too_many_arguments)]
    fn store(
        &self,
        mv: Move,
        best: i32,
        depth: i32,
        alpha: i32,
        beta: i32,
        evaluation: i32,
        ply: usize,
    ) {
        let bound = if best >= beta {
            Bound::Lower
        } else if best > alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        let score = score_to_table(best, ply);
        let evaluation = if evaluation == -INFINITE { NO_EVALUATION } else { evaluation };
        let entry = Entry { mv, score, depth, bound, main_line: false, evaluation };
        self.table.put(self.position.key(), entry);
    }

    /// Is this position so good for the side to move that we can stop here? If
    /// so, returns a score of at least `beta`. This is a guess that is wrong now
    /// and then, but the time saved makes the search much deeper.
    fn far_ahead(
        &mut self,
        evaluation: i32,
        improving: bool,
        beta: i32,
        depth: i32,
        ply: usize,
    ) -> Option<i32> {
        let policy = &self.policy;
        // Ahead by about a pawn for every move left to search: the opponent
        // will hardly catch up ("reverse futility pruning"). If our position is
        // improving, one pawn less is enough.
        let moves_left = depth - if improving { policy.ahead_improving } else { 0 };
        if depth <= policy.ahead_max_depth
            && evaluation - policy.ahead_per_move * moves_left >= beta
        {
            return Some(evaluation);
        }
        // Let the opponent move twice in a row. If we are still ahead after a
        // shallower search, a real move would be even better ("null move
        // pruning"). Two passes in a row would prove nothing.
        if depth >= policy.pass_min_depth
            && evaluation >= beta
            && self.position.last_move() != Move::NONE
        {
            let left = depth - policy.pass_reduction - depth / policy.pass_depth_divisor;
            self.evaluator.pass();
            self.position.pass();
            let score = -self.node(-beta, -beta + 1, left, ply + 1);
            self.undo();
            if !self.stopped && score >= beta {
                // A mate found after passing is not a real mate.
                return Some(if score >= MATE_LIMIT { beta } else { score });
            }
        }
        None
    }

    /// Follow captures until the position is quiet.
    fn quiescence(&mut self, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.lines[ply].clear();
        self.count_node();
        if self.stopped {
            return 0;
        }
        if let Some(score) = self.result_by_rule(ply) {
            return score;
        }
        if ply >= MAX_PLY {
            return self.evaluate();
        }
        // Even a deeper result from the table is welcome here.
        let known = self.table.get(self.position.key()).filter(|_| self.selective);
        if let Some(entry) = known.filter(|_| beta - alpha == 1)
            && let Some(score) = decisive_score(entry, alpha, beta, ply)
        {
            return score;
        }
        // When in check, all moves must be tried, and passing is no option.
        let in_check = self.position.in_check();
        let mut best = -MATE + ply as i32;
        let mut evaluation = -INFINITE;
        if !in_check {
            // The player need not capture, so the score is at least this.
            evaluation = self.evaluate_known(known);
            best = evaluation;
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        let moves = legal_moves(&self.position);
        if moves.is_empty() {
            return -MATE + ply as i32;
        }
        let first = known.map_or(Move::NONE, |entry| entry.mv);
        let picker = Picker::new(&self.position, &moves, first, &self.history, ply, !in_check);
        let old_alpha = alpha;
        let mut best_move = Move::NONE;
        for mv in picker {
            // A capture that loses material hardly ever helps.
            let least = self.policy.capture_min_gain;
            if self.selective && !in_check && !exchange_gains(&self.position, mv, least) {
                continue;
            }
            self.play(mv);
            let score = -self.quiescence(-beta, -alpha, ply + 1);
            self.undo();
            if self.stopped {
                return 0;
            }
            best = best.max(score);
            if score > alpha {
                alpha = score;
                best_move = mv;
                self.remember_line(mv, ply);
                if alpha >= beta {
                    break;
                }
            }
        }
        if self.selective {
            self.store(best_move, best, 0, old_alpha, beta, evaluation, ply);
        }
        best
    }

    /// The best line from here is this move and the best line after it.
    fn remember_line(&mut self, mv: Move, ply: usize) {
        let (here, next) = self.lines.split_at_mut(ply + 1);
        here[ply].clear();
        here[ply].push(mv);
        here[ply].extend_from_slice(&next[0]);
    }
}

impl<'a> Style<'a> for Searcher<'a> {
    fn base(&mut self) -> &mut Searcher<'a> {
        self
    }

    /// Search from the root. The score is usually close to that of the previous
    /// depth, and a small window around it lets the search skip more. If the
    /// score falls outside, search again with a wider window ("aspiration
    /// windows").
    fn root(&mut self, previous: i32, depth: i32) -> i32 {
        self.root_depth = depth;
        if depth < self.policy.window_min_depth {
            return self.node(-INFINITE, INFINITE, depth, 0);
        }
        let mut width = self.policy.window;
        let mut alpha = (previous - width).max(-INFINITE);
        let mut beta = (previous + width).min(INFINITE);
        loop {
            let score = self.node(alpha, beta, depth, 0);
            width *= self.policy.window_growth;
            if self.stopped {
                return score;
            } else if score <= alpha && alpha > -INFINITE {
                alpha = (score - width).max(-INFINITE);
            } else if score >= beta && beta < INFINITE {
                beta = (score + width).min(INFINITE);
            } else {
                return score;
            }
        }
    }
}

/// The score of a known position, if it already answers the question asked by
/// the window from `alpha` to `beta`.
fn decisive_score(entry: Entry, alpha: i32, beta: i32, ply: usize) -> Option<i32> {
    let score = score_from_table(entry.score, ply);
    let decides = match entry.bound {
        Bound::Exact => true,
        Bound::Lower => score >= beta,
        Bound::Upper => score <= alpha,
        Bound::Unknown => false,
    };
    decides.then_some(score)
}

/// The score that no other move may reach if the move in this entry is to count
/// as much better than the rest. `None` if we know too little about the move.
fn singular_goal(policy: &SimplePolicy, entry: Entry, depth: i32, ply: usize) -> Option<i32> {
    let score = score_from_table(entry.score, ply);
    // An upper bound means that no move was good, so there is no best one.
    let reliable = entry.depth >= depth - policy.single_known_depth && entry.bound != Bound::Upper;
    (entry.mv != Move::NONE && reliable && score.abs() < MATE_LIMIT)
        .then_some(score - policy.single_margin * depth)
}

/// Compare with our last turn, two moves ago. In check there is no evaluation,
/// and without one we do not claim an improvement.
fn is_improving(before: i32, now: i32) -> bool {
    before > -INFINITE && now > before
}

/// Are we so far behind that a quiet move will not help? The more moves are left
/// to search, the more can still change.
fn is_hopeless(policy: &SimplePolicy, evaluation: i32, depth: i32, alpha: i32) -> bool {
    evaluation + policy.futility_base + policy.futility_per_move * depth <= alpha
}

/// Have so many moves failed that the next ones will probably fail too?
/// `number` is 0 for the first move.
fn is_late(policy: &SimplePolicy, depth: i32, number: usize) -> bool {
    number as i32 > policy.late_moves_base + policy.late_moves_per_depth * depth * depth
}

/// How much less deeply to search the move with this number (0 is the first).
///
/// `past` is the move's history score: moves that were good in other positions
/// are searched deeper, moves that were bad less deeply. If our position is not
/// `improving`, all late moves are searched less deeply.
fn reduction(policy: &SimplePolicy, depth: i32, number: usize, past: i32, improving: bool) -> i32 {
    let [base, growth] = [policy.late_base, policy.late_growth].map(|n| n as f32 / 100.0);
    let reduction = (depth as f32).ln() * (number as f32).ln() * growth + base;
    let most = policy.late_history_max;
    let change = (past / policy.late_history).clamp(-most, most);
    let less = (reduction as i32 - change).clamp(0, depth - 2);
    let more = if improving { 0 } else { policy.late_not_improving };
    (less + more).min(depth - 2)
}

// "Mate in 5 from the root" depends on where the position was found. The table
// must store "mate in 3 from here" instead.

fn score_to_table(score: i32, ply: usize) -> i32 {
    if score >= MATE_LIMIT {
        score + ply as i32
    } else if score <= -MATE_LIMIT {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_table(score: i32, ply: usize) -> i32 {
    if score >= MATE_LIMIT {
        score - ply as i32
    } else if score <= -MATE_LIMIT {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
#[path = "../../tests/common/mod.rs"]
#[allow(dead_code)]
mod common;

#[cfg(test)]
mod tests {
    use super::*;

    use crate::nnue::features::FeatureSet;
    use ordering::is_pointless;

    #[test]
    fn history_changes_the_reduction() {
        let policy = SimplePolicy::default();
        let neutral = reduction(&policy, 10, 20, 0, true);
        assert!(neutral > 2);
        assert_eq!(reduction(&policy, 10, 20, 2999, true), neutral);
        assert_eq!(reduction(&policy, 10, 20, 3000, true), neutral - 1);
        assert_eq!(reduction(&policy, 10, 20, -3000, true), neutral + 1);
        // Never by more than 2.
        assert_eq!(reduction(&policy, 10, 20, 16_000, true), neutral - 2);
        assert_eq!(reduction(&policy, 10, 20, -16_000, true), neutral + 2);
        // Never deeper than normal, and at least one move remains to be searched.
        for depth in 3..40 {
            for number in 3..100 {
                for past in [-16_000, 0, 16_000] {
                    assert!(
                        (0..=depth - 2).contains(&reduction(&policy, depth, number, past, true))
                    );
                }
            }
        }
    }

    #[test]
    fn helpers_use_the_same_policy() {
        let policy = SimplePolicy { window: 25, ..SimplePolicy::default() };
        let limits =
            limits_of_helper(Limits { nodes: Some(1), simple: policy, ..Limits::default() });
        assert_eq!((limits.nodes, limits.simple), (None, policy));
    }

    #[test]
    fn gives_up_only_when_far_behind() {
        let policy = SimplePolicy::default();
        assert!(is_hopeless(&policy, -280, 1, 0));
        assert!(!is_hopeless(&policy, -279, 1, 0));
        assert!(!is_hopeless(&policy, -280, 2, 0)); // one more move to catch up
        assert!(is_hopeless(&policy, 100, 1, 380)); // what counts is the difference
        // The policy decides how far is "far".
        let patient = SimplePolicy { futility_per_move: 181, ..policy };
        assert!(!is_hopeless(&patient, -280, 1, 0));
        assert!(is_late(&policy, 1, 7) && !is_late(&policy, 1, 6) && !is_late(&policy, 2, 7));
    }

    #[test]
    fn improving_positions_are_searched_deeper() {
        let policy = SimplePolicy::default();
        assert!(is_improving(50, 80));
        assert!(!is_improving(80, 80));
        assert!(!is_improving(80, -INFINITE)); // in check now
        assert!(!is_improving(-INFINITE, 80)); // in check before
        assert_eq!(reduction(&policy, 10, 20, 0, false), reduction(&policy, 10, 20, 0, true) + 1);
        assert_eq!(reduction(&policy, 3, 90, 0, false), 1); // still searches one move
    }

    #[test]
    fn the_table_keeps_the_evaluation() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let (stop, table) = (AtomicBool::new(false), Table::new(1));
        let start = Position::start();
        // In the second position, the side to move is in check: no evaluation.
        let in_check = "4k4/9/9/9/4R4/9/9/9/4K4 w - 1".parse().unwrap();
        for (position, evaluated) in [(start, true), (in_check, false)] {
            let mut searcher = Searcher::new(&position, &network, &table, Limits::default(), &stop);
            searcher.node(-INFINITE, INFINITE, 2, 1);
            let entry = table.get(position.key()).unwrap();
            let expected = if evaluated { searcher.evaluate() } else { NO_EVALUATION };
            assert_eq!(entry.evaluation, expected);
            if evaluated {
                // A stored evaluation is used, without asking the network again.
                let entry = Entry { evaluation: 123, ..entry };
                assert_eq!(searcher.evaluate_known(Some(entry)), 123);
            }
        }
    }

    #[test]
    fn leaves_out_the_excluded_move() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let (stop, table) = (AtomicBool::new(false), Table::new(1));
        let mut searcher =
            Searcher::new(&Position::start(), &network, &table, Limits::default(), &stop);
        let score = searcher.node(-INFINITE, INFINITE, 3, 1);
        let key = searcher.position.key();
        let before = table.get(key).unwrap();
        // Other moves reach a very low goal, but not one above the best score.
        assert!(searcher.score_of_others(before.mv, -MATE_LIMIT, 7, 1) >= -MATE_LIMIT);
        assert!(searcher.score_of_others(before.mv, score + 1, 7, 1) <= score);
        searcher.excluded[1] = before.mv;
        searcher.node(-INFINITE, INFINITE, 3, 1);
        assert_ne!(searcher.lines[1][0], before.mv);
        // The table still describes the whole position, and the next search
        // tries all moves again.
        let after = table.get(key).unwrap();
        assert_eq!((after.mv, after.score, after.depth), (before.mv, before.score, before.depth));
        assert_eq!(searcher.excluded[1], Move::NONE);
    }

    #[test]
    fn an_only_move_has_no_rivals() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let (stop, table) = (AtomicBool::new(false), Table::new(1));
        // The king in the corner must take the gold that gives check.
        let position: Position = "k8/1G7/9/9/9/9/9/9/8K w - 1".parse().unwrap();
        let moves = legal_moves(&position);
        assert_eq!(moves.len(), 1);
        let mut searcher = Searcher::new(&position, &network, &table, Limits::default(), &stop);
        assert!(searcher.score_of_others(moves[0], 0, 7, 1) < 0);
    }

    #[test]
    fn singular_goals() {
        let policy = SimplePolicy::default();
        let mv = Position::start().parse_move("7g7f").unwrap();
        let entry = Entry {
            mv,
            score: 100,
            depth: 7,
            bound: Bound::Lower,
            main_line: false,
            evaluation: 0,
        };
        assert_eq!(singular_goal(&policy, entry, 10, 1), Some(60));
        assert_eq!(singular_goal(&policy, entry, 11, 1), None); // not searched deeply enough
        assert_eq!(singular_goal(&policy, Entry { bound: Bound::Upper, ..entry }, 10, 1), None);
        assert_eq!(singular_goal(&policy, Entry { mv: Move::NONE, ..entry }, 10, 1), None);
        assert_eq!(singular_goal(&policy, Entry { score: MATE - 5, ..entry }, 10, 1), None);
    }

    /// The search without any skipping: simple, slow, and surely right.
    fn plain_negamax(searcher: &mut Searcher, depth: i32, ply: usize) -> i32 {
        if depth <= 0 {
            return searcher.quiescence(-INFINITE, INFINITE, ply);
        }
        if ply > 0
            && let Some(score) = searcher.result_by_rule(ply)
        {
            return score;
        }
        let mut best = -MATE + ply as i32;
        for &mv in legal_moves(&searcher.position).iter() {
            if !is_pointless(&searcher.position, mv) {
                searcher.play(mv);
                best = best.max(-plain_negamax(searcher, depth - 1, ply + 1));
                searcher.undo();
            }
        }
        best
    }

    #[test]
    fn skipping_moves_does_not_change_the_score() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let stop = AtomicBool::new(false);
        let lines = include_str!("../../tests/legal_moves.txt").lines();
        let mut compared = 0;
        for line in lines.step_by(75) {
            let position: Position = line.split('|').next().unwrap().parse().unwrap();
            let moves = legal_moves(&position).len();
            if moves == 0 || moves > 120 || can_declare_win(&position) {
                continue;
            }
            let table = Table::new(1);
            let mut searcher = Searcher::new(&position, &network, &table, Limits::default(), &stop);
            searcher.selective = false;
            let score = searcher.node(-INFINITE, INFINITE, 2, 0);
            assert_eq!(score, plain_negamax(&mut searcher, 2, 0), "{position}");
            compared += 1;
        }
        assert!(compared >= 20, "only {compared} positions");
    }
}
