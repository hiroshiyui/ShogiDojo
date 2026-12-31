//! Not always the best move: playing with some randomness.
//!
//! The search finds the best move, so an engine plays the same game again and
//! again, and it plays at full strength. Both are dull for a human opponent. A
//! **temperature** loosens this: at 0 the best move is played, above 0 worse
//! moves are played too, the worse the more rarely.
//!
//! The unit is a pawn (100 points). At temperature T, a move that is T pawns
//! worse than the best is chosen about a third as often (1/e = 0.37):
//!
//! | Worse by | T = 0.2 | T = 0.5 | T = 1.0 |
//! |---|---|---|---|
//! | half a pawn | 0.08 | 0.37 | 0.61 |
//! | a pawn | 0.007 | 0.14 | 0.37 |
//! | three pawns | 0.0000003 | 0.002 | 0.05 |
//!
//! It means the same as in our app SeiShinGakuen_ShougiBu, where this comes from.
//!
//! ## How to know how good the other moves are
//!
//! Alpha-beta is fast because it only proves that the other moves are *not
//! better*. It does not know how much worse they are. So we ask again:
//!
//! 1. Half of the time finds the best move, as always.
//! 2. A quick look at every other move: play it, and follow the captures until
//!    the position is quiet. The first search, `simple`, does this for all
//!    profiles. This takes a few dozen positions per move.
//! 3. The other half of the time goes to the most promising of them, with a
//!    search of its own for each.

use super::time::Budget;
use super::{Decision, INFINITE, Limits, MATE, MATE_LIMIT, Report, Searcher, Table, search};
use crate::movegen::legal_moves;
use crate::nnue::Network;
use crate::position::Position;
use crate::rules::outcome;
use crate::types::Move;
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

/// Choose among this many of the best moves. Without a limit, dozens of
/// pointless moves would together become a likely choice.
const CANDIDATES: usize = 8;
/// Every other move counts as at least this much worse than the best (points).
/// The short searches often find a move as good as the best, or even better, but
/// the longer search knows more. Without this, a move that only *looks* equal
/// would be played as often as the best one, however low the temperature is.
const HANDICAP: i32 = 10;
/// One unit of temperature.
const PAWN: f64 = 100.0;
/// Someone who is ahead by this much wins anyway: more makes no difference.
const DECIDED: i32 = 3000;
/// Except for a mate, which counts this much more, and less for every move it
/// takes. So a low temperature finishes the game; a high one may miss the mate.
const MATE_BONUS: i32 = 300;
const MATE_BONUS_PER_MOVE: i32 = 40;

/// A source of random numbers ("SplitMix64"). Good enough for games, not for
/// secrets. The standard library of Rust has none.
pub struct Dice(u64);

impl Dice {
    /// Different in every program run.
    pub fn random() -> Dice {
        // The standard library seeds its hash tables at random; we borrow that.
        Dice(RandomState::new().hash_one(0))
    }

    /// The same numbers for the same seed, to repeat a game.
    pub fn from_seed(seed: u64) -> Dice {
        Dice(seed)
    }

    /// A number from 0 up to, but not including, 1.
    pub fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^= bits >> 31;
        // An `f64` holds 53 bits exactly.
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Like [`search`], but at a `temperature` above 0 it may choose a worse move.
/// All together stays within `limits`, except for the quick look, which always
/// takes some thousand positions.
///
/// Without any limit, the search for the best move only ends when it is
/// stopped, and then the best move is played.
#[allow(clippy::too_many_arguments)] // those of `search`, and two more
pub fn search_loosely(
    position: &Position,
    network: &Network,
    table: &Table,
    limits: Limits,
    temperature: f64,
    dice: &mut Dice,
    stop: &AtomicBool,
    report: &mut dyn FnMut(&Report),
) -> (Decision, Report) {
    if temperature <= 0.0 {
        return search(position, network, table, limits, stop, report);
    }
    let start = Instant::now();
    let (decision, best) = search(position, network, table, half(limits), stop, report);
    // Nothing to choose if we resign or declare a win.
    let Decision::Play(best_move) = decision else { return (decision, best) };
    let mut nodes = best.nodes;
    let mut rated = rate(position, network, limits, best_move, stop, &mut nodes);
    rated.truncate(CANDIDATES - 1);
    let share = part(limits, rated.len());
    let mut position = position.clone();
    for (mv, score) in &mut rated {
        position.play(*mv);
        // If the move ends the game, the quick look has seen it already.
        if outcome(&position).is_none() {
            let (_, reply) = search(&position, network, table, share, stop, &mut |_| ());
            nodes += reply.nodes;
            // If not even depth 1 was completed, the quick look knows better.
            if reply.depth > 0 {
                *score = seen_from_before(-reply.score);
            }
        }
        position.undo();
        *score = limited(*score, best.score);
    }
    rated.insert(0, (best_move, best.score));
    let (mv, score) = rated[choose(&rated, temperature, dice)];
    let nodes_and_time = Report { nodes, time: start.elapsed(), ..best };
    if mv == best_move {
        return (decision, nodes_and_time);
    }
    let chosen = Report { score, line: vec![mv], ..nodes_and_time };
    report(&chosen); // so that the app shows the move we really play
    (Decision::Play(mv), chosen)
}

/// The quick look at every move but `best`; the best of them first.
fn rate(
    position: &Position,
    network: &Network,
    limits: Limits,
    best: Move,
    stop: &AtomicBool,
    nodes: &mut u64,
) -> Vec<(Move, i32)> {
    // A small table of its own, because what a quick look finds would only push
    // better results out of the large one.
    let table = Table::new(1);
    let limits = Limits { simple: limits.simple, ..Limits::default() };
    let mut searcher = Searcher::new(position, network, &table, limits, stop);
    let mut rated = Vec::new();
    for &mv in legal_moves(position).iter().filter(|&&mv| mv != best) {
        if stop.load(Relaxed) {
            break; // choose among those we have
        }
        searcher.play(mv);
        let score = -searcher.quiescence(-INFINITE, INFINITE, 1);
        searcher.undo();
        if searcher.stopped {
            break;
        }
        rated.push((mv, score));
    }
    *nodes += searcher.nodes;
    rated.sort_by_key(|&(_, score)| -score);
    rated
}

/// Half of the limits, for the best move.
fn half(limits: Limits) -> Limits {
    let time = limits.time.map(|time| Budget { soft: time.soft / 2, hard: time.hard / 2 });
    Limits { nodes: limits.nodes.map(|nodes| (nodes / 2).max(1)), time, ..limits }
}

/// The share of one of `count` moves in the other half. The move itself is
/// played already, so one move less is left to search.
fn part(limits: Limits, count: usize) -> Limits {
    let limits = half(limits);
    let count = count.max(1) as u32;
    Limits {
        depth: limits.depth.map(|depth| (depth - 1).max(1)),
        nodes: limits.nodes.map(|nodes| (nodes / count as u64).max(1)),
        time: limits.time.map(|time| Budget::fixed(time.soft / count)),
        ..limits
    }
}

/// The longer search has the last word on which move is the best.
fn limited(score: i32, best: i32) -> i32 {
    score.min(best - HANDICAP)
}

/// A mate is one move further away before the move than after it.
fn seen_from_before(score: i32) -> i32 {
    if score.abs() > MATE_LIMIT { score - score.signum() } else { score }
}

/// Draw one of the moves; `rated[0]` is the best. Returns its number.
fn choose(rated: &[(Move, i32)], temperature: f64, dice: &mut Dice) -> usize {
    let weights = weights(rated, temperature);
    // Lay the weights end to end, and throw a dart at the whole length.
    let mut dart = dice.roll() * weights.iter().sum::<f64>();
    for (number, weight) in weights.iter().enumerate() {
        dart -= weight;
        if dart < 0.0 {
            return number;
        }
    }
    0
}

/// How likely each move is, compared with the first.
fn weights(rated: &[(Move, i32)], temperature: f64) -> Vec<f64> {
    let worth = |score: i32| {
        let bonus = (MATE_BONUS - MATE_BONUS_PER_MOVE * (MATE - score.abs())).max(0);
        (score.clamp(-DECIDED, DECIDED) + bonus * score.signum()) as f64
    };
    let best = worth(rated[0].1);
    rated.iter().map(|&(_, score)| ((worth(score) - best) / (temperature * PAWN)).exp()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue::features::FeatureSet;
    use crate::search::{Profile, common};
    use std::collections::HashSet;

    fn weigh(scores: &[i32], temperature: f64) -> Vec<f64> {
        let rated: Vec<_> = scores.iter().map(|&score| (Move::NONE, score)).collect();
        weights(&rated, temperature)
    }

    #[test]
    fn worse_moves_become_likelier_with_temperature() {
        let [calm, loose] = [0.5, 1.0].map(|t| weigh(&[50, -50, -MATE], t));
        assert_eq!((calm[0], loose[0]), (1.0, 1.0));
        assert!((loose[1] - (-1.0f64).exp()).abs() < 1e-9 && calm[1] < loose[1]);
        assert!(loose[2] < 1e-9);
    }

    #[test]
    fn the_best_move_has_no_equal() {
        // Two moves that look as good as the best, or better.
        let rated: Vec<_> = [100, limited(100, 100), limited(180, 100)].into();
        assert_eq!(rated, [100, 90, 90]);
        assert!(weigh(&rated, 0.01)[1] < 0.0001); // practically never
        assert!(weigh(&rated, 1.0)[1] > 0.9); // nearly as often
        assert_eq!(limited(-50, 100), -50); // clearly worse anyway
    }

    #[test]
    fn a_mate_beats_other_winning_moves() {
        let strict = weigh(&[MATE - 1, MATE - 3, 9000, 4000], 0.1);
        assert!(strict[1] < 0.001 && strict[2] == strict[3] && strict[2] < 1e-6);
        // A beginner may miss it.
        assert!((0.02..0.2).contains(&weigh(&[MATE - 1, 9000], 1.2)[1]));
        // The losing side puts the mate off.
        let lost = weigh(&[-9000, 7 - MATE, 3 - MATE], 0.1);
        assert!(lost[0] > lost[1] && lost[1] > 1000.0 * lost[2]);
    }

    #[test]
    fn chooses_as_often_as_the_weights_say() {
        let rated = [(Move::NONE, 100), (Move::NONE, 0)]; // weights 1 and 0.37
        let mut dice = Dice::from_seed(1);
        let second = (0..10_000).filter(|_| choose(&rated, 1.0, &mut dice) == 1).count();
        assert!((2_500..2_900).contains(&second), "{second}"); // 0.37 / 1.37 = 27%
    }

    #[test]
    fn dice_are_fair_and_repeatable() {
        let rolls = |seed| {
            let mut dice = Dice::from_seed(seed);
            (0..1_000).map(|_| dice.roll()).collect::<Vec<_>>()
        };
        assert_eq!(rolls(7), rolls(7));
        assert_ne!(rolls(7), rolls(8));
        assert!(rolls(7).iter().all(|roll| (0.0..1.0).contains(roll)));
        assert!((0.45..0.55).contains(&(rolls(7).iter().sum::<f64>() / 1_000.0)));
        assert_ne!(Dice::random().roll(), Dice::random().roll());
    }

    #[test]
    fn the_quick_look_sees_mates_and_captures() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let stop = AtomicBool::new(false);
        // Only the gold on 5b, which the pawn protects, gives mate.
        let position: Position = "4k4/9/4P4/9/9/9/9/9/4K4 b G 1".parse().unwrap();
        let mut nodes = 0;
        let rated = rate(&position, &network, Limits::default(), Move::NONE, &stop, &mut nodes);
        assert_eq!(rated.len(), legal_moves(&position).len());
        assert_eq!((rated[0].0.to_string().as_str(), rated[0].1), ("G*5b", MATE - 1));
        assert!(rated.last().unwrap().1 < MATE_LIMIT && nodes >= rated.len() as u64);
        // The move that is left out is not rated.
        let others = rate(&position, &network, Limits::default(), rated[0].0, &stop, &mut nodes);
        assert_eq!(others.len(), rated.len() - 1);
    }

    #[test]
    fn plays_different_moves_only_with_a_temperature() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let (stop, start) = (AtomicBool::new(false), Position::start());
        for profile in [Profile::Dojo, Profile::Yaneuraou, Profile::Simple] {
            let limits = Limits { nodes: Some(2_000), profile, ..Limits::default() };
            let mut dice = Dice::from_seed(3);
            let mut play = |temperature| {
                let table = Table::new(1);
                let mut last = Vec::new();
                let mut report = |report: &Report| last = report.line.clone();
                let (decision, result) = search_loosely(
                    &start,
                    &network,
                    &table,
                    limits,
                    temperature,
                    &mut dice,
                    &stop,
                    &mut report,
                );
                let Decision::Play(mv) = decision else { panic!("{decision:?}") };
                assert!(legal_moves(&start).contains(&mv));
                assert_eq!((result.line[0], last[0]), (mv, mv));
                mv.to_string()
            };
            let mut moves =
                |temperature| (0..12).map(|_| play(temperature)).collect::<HashSet<_>>();
            assert_eq!(moves(0.0).len(), 1);
            let loose = moves(20.0).len();
            assert!((3..=CANDIDATES).contains(&loose), "{loose}");
        }
    }

    #[test]
    fn a_stopped_search_plays_the_best_move() {
        let network = Network::from_bytes(&common::random_file(FeatureSet::Kp)).unwrap();
        let (start, table) = (Position::start(), Table::new(1));
        let (decision, _) = search_loosely(
            &start,
            &network,
            &table,
            Limits::default(),
            1.0,
            &mut Dice::random(),
            &AtomicBool::new(true),
            &mut |_| (),
        );
        assert!(matches!(decision, Decision::Play(mv) if legal_moves(&start).contains(&mv)));
    }

    #[test]
    fn divides_the_limits() {
        use std::time::Duration;
        let time = Budget { soft: Duration::from_secs(4), hard: Duration::from_secs(8) };
        let limits =
            Limits { depth: Some(6), nodes: Some(8_000), time: Some(time), ..Limits::default() };
        let (first, each) = (half(limits), part(limits, 4));
        assert_eq!((first.depth, first.nodes), (Some(6), Some(4_000)));
        assert_eq!((each.depth, each.nodes), (Some(5), Some(1_000)));
        // All together, never longer than the hard limit.
        assert!(first.time.unwrap().hard + 4 * each.time.unwrap().hard <= time.hard);
    }
}
