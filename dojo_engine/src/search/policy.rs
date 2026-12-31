//! The numbers of the profile `dojo`, all in one place. **This is where it gets
//! its own character.**
//!
//! `dojo` and `yaneuraou` share one search, in `search/yaneuraou/`. It cannot look
//! at everything, so it skips moves that are probably useless and looks less
//! deeply at others. *How* it does this is written there; *how much* is decided by
//! numbers, and each profile has its own:
//!
//! - `yaneuraou`: those of YaneuraOu, in `search/yaneuraou/numbers.rs`. They stay.
//! - `dojo`: the ones here, and some randomness (`temperature`). On 2027-01-01 they began as a copy of the others, so
//!   that `dojo` was equally strong from the start. Every number that we change,
//!   because another one won a match, makes it more our own.
//!
//! ## Trying another number
//!
//! No need to build the engine again. The USI option `Policy` changes numbers
//! by name, so one program can play against itself:
//!
//! ```text
//! dojo_match --new dojo_usi --old dojo_usi --option EvalFile=nn.bin \
//!     --option TemperaturePercent=0 \
//!     --new-option Policy=futility_per_move=100,late_moves_base=4
//! ```
//!
//! `TemperaturePercent=0` switches off the randomness for the match, so that the
//! better number wins and not the better luck.
//!
//! If the new number wins, write it here as the default, and note the match in
//! `README.md`.
//!
//! ## Units
//!
//! - **Points**: the score of a position. About 100 is a pawn.
//! - **Depth**: how many moves are still to be searched.
//! - **The past** of a move: points for being good or bad in other positions, up
//!   to some ten thousand. They are no points of the score.
//!
//! What the search *learns* is weighted by more numbers. Those are finely tuned to
//! each other and stay in `search/yaneuraou/`, for both profiles.

/// Defines a struct of numbers from a list of `name: default in lowest..=highest;`.
///
/// Every number is needed in four places: in the struct, in its default, when it
/// is set by name, and in the list of all numbers. This macro writes all four, so
/// a new number needs only one entry in the list.
macro_rules! numbers {
    (
        $(#[doc = $about:literal])*
        $Numbers:ident {
            $($(#[doc = $text:literal])* $name:ident: $default:literal in $low:literal..=$high:literal;)*
        }
    ) => {
        $(#[doc = $about])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct $Numbers {
            $($(#[doc = $text])* pub $name: i32,)*
        }

        impl Default for $Numbers {
            fn default() -> $Numbers {
                $Numbers { $($name: $default,)* }
            }
        }

        impl $Numbers {
            /// Every number: its name, default, lowest and highest value.
            pub const ALL: &'static [(&'static str, i32, i32, i32)] =
                &[$((stringify!($name), $default, $low, $high),)*];

            /// Change one number. Values that could break the search are refused.
            pub fn set(&mut self, name: &str, value: i32) -> Result<(), String> {
                match name {
                    $(stringify!($name) => {
                        if !($low..=$high).contains(&value) {
                            return Err(format!("{name} must be from {} to {}", $low, $high));
                        }
                        self.$name = value;
                    })*
                    _ => {
                        let names: Vec<_> = Self::ALL.iter().map(|number| number.0).collect();
                        return Err(format!("no number '{name}'; there are {}", names.join(", ")));
                    }
                }
                Ok(())
            }
        }

        impl std::str::FromStr for $Numbers {
            type Err = String;

            /// Reads `name=value,name=value`. Everything not named keeps its
            /// default, so an empty text gives the default numbers.
            fn from_str(text: &str) -> Result<$Numbers, String> {
                let mut numbers = $Numbers::default();
                for part in text.split(',').map(str::trim).filter(|part| !part.is_empty()) {
                    let (name, value) = part
                        .split_once('=')
                        .ok_or_else(|| format!("'{part}' is not name=value"))?;
                    let value =
                        value.trim().parse().map_err(|_| format!("'{part}' has no number"))?;
                    numbers.set(name.trim(), value)?;
                }
                Ok(numbers)
            }
        }
    };
}
pub(super) use numbers;

numbers! {
    /// The numbers of the profile `dojo`. `Policy::default()` is what it plays with.
    Policy {
        // ---- Playing with some randomness: what makes `dojo` different ----

        /// How loosely `dojo` plays, in hundredths of a pawn: a move that is this
        /// much worse than the best is played about a third as often. 0: always the
        /// best move. See [`super::temperature`]. Set it to 0 to compare other
        /// numbers, because it costs strength.
        temperature: 20 in 0..=200;
        /// This many percent of the thinking time go into the other moves. Lower:
        /// the best move is searched better, but the others may hide a mistake.
        random_effort: 25 in 5..=75;

        // ---- Positions that are already decided, or nearly ----

        /// Far behind, only captures can help ("razoring"). Look at nothing else if we
        /// are behind by this many points...
        behind_base: 502 in 0..=5000;
        /// ... plus this many times depth x depth. Higher: gives up later.
        behind_per_depth: 306 in 0..=5000;
        /// Far ahead, the opponent will not allow this position ("reverse futility
        /// pruning"). Used up to this depth.
        ahead_max_depth: 14 in 0..=40;
        /// Stop if we are ahead by this many points for every move left to search.
        /// Lower: stops more often, and is wrong more often.
        ahead_per_move: 76 in 1..=500;
        /// ... but by this many less if the position is new to us.
        ahead_new: 21 in 0..=100;
        /// If our position is improving, this many 1024ths of a move less are enough.
        ahead_improving: 2686 in 0..=10_000;
        /// The same if the opponent's last move made things worse for them.
        ahead_opponent_worse: 362 in 0..=10_000;
        /// Let the opponent move twice ("null move pruning") if we are ahead by this
        /// many points...
        pass_margin: 378 in -1000..=2000;
        /// ... minus this many for every move left to search...
        pass_per_move: 16 in 0..=200;
        /// ... and minus this many if our position is improving.
        pass_improving: 53 in 0..=500;
        /// After such a pass, search this much less deeply...
        pass_reduction: 7 in 1..=15;
        /// ... and 1 less for every so many moves of depth. Lower: less deeply.
        pass_depth_divisor: 3 in 1..=20;
        /// A capture that wins this many points more than needed in a shallow search
        /// will also do so in a deep one ("ProbCut").
        proof_margin: 224 in 1..=2000;
        /// This many points less are enough if our position is improving.
        proof_improving: 61 in 0..=500;
        /// Only from this depth on.
        proof_min_depth: 3 in 1..=20;
        /// The shallow search is this much less deep.
        proof_reduction: 4 in 1..=10;
        /// The same without a search, if the table knows a score that is this many
        /// points better than needed.
        proof_known: 416 in 1..=3000;

        // ---- Changing the depth of a whole position ----

        /// If the last move was shortened by at least this much, but was not bad, look
        /// 1 deeper after all.
        hindsight_deeper: 3 in 1..=20;
        /// If it was shortened by at least this much, and was clearly bad, look 1 less
        /// deeply.
        hindsight_shallower: 2 in 1..=20;
        /// "Clearly bad" means that both evaluations together differ by this many
        /// points.
        hindsight_margin: 173 in 0..=2000;
        /// From this depth on, look 1 less deeply if the table knows no move here: the
        /// order would be poor.
        unknown_min_depth: 6 in 2..=30;
        /// Once a good move is found, the others are searched this much less deeply.
        success_reduction: 2 in 0..=5;

        // ---- Skipping moves that are probably useless ----

        /// After this many moves...
        late_moves_base: 3 in 1..=100;
        /// ... plus this many hundredths of depth x depth, skip all quiet moves that
        /// are left ("late move pruning"); after half as many if our position is not
        /// improving. Higher: skips less.
        late_moves_per_depth: 100 in 0..=1000;
        /// Skip a quiet move that cannot help enough ("futility pruning"), if at most
        /// this depth is left after shortening.
        futility_max_depth: 12 in 0..=40;
        /// It could still win us this many points...
        futility_base: 42 in 0..=1000;
        /// ... plus this many for every move left to search...
        futility_per_move: 120 in 0..=1000;
        /// ... plus this many if no good move has been found yet...
        futility_no_move: 151 in 0..=1000;
        /// ... plus this many if we are better than needed. Higher: skips less.
        futility_above: 86 in 0..=1000;
        /// Skip a quiet move if it was this bad in the past, for every move of depth.
        bad_history: 4097 in 0..=20_000;
        /// A past this good counts as one move more depth for these decisions.
        history_depth: 3220 in 100..=30_000;
        /// Skip a quiet move that loses more material than this times depth x depth.
        quiet_loss: 25 in 0..=500;
        /// The same for captures: skip those that cannot help enough, up to this depth.
        capture_max_depth: 6 in 0..=40;
        /// A capture could still win us this many points more than the piece...
        capture_base: 218 in 0..=2000;
        /// ... plus this many for every move left to search...
        capture_per_move: 223 in 0..=2000;
        /// ... plus this many 1024ths of its past.
        capture_history: 131 in 0..=1024;
        /// Skip a capture that loses more material than this for every move of depth...
        capture_loss: 167 in 0..=1000;
        /// ... plus this many 1024ths of its past.
        capture_loss_history: 34 in 0..=1024;

        // ---- Looking deeper when one move is much better ("singular extension") ----

        /// Only from this depth on, because finding out costs time.
        single_min_depth: 6 in 3..=30;
        /// The table must know the move from a search at most this much shallower.
        single_known_depth: 3 in 0..=20;
        /// "Much better" means by this many 55ths of a point for every move of depth.
        /// Lower: more moves are extended.
        single_margin: 60 in 0..=1000;
        /// This many more if the position was once part of the best line.
        single_margin_line: 66 in 0..=1000;
        /// Look 2 deeper if it is better by this many points more...
        single_twice: -4 in -500..=1000;
        /// ... plus this many in the best line...
        single_twice_line: 212 in 0..=1000;
        /// ... minus this many if the move takes nothing.
        single_twice_quiet: 182 in 0..=1000;
        /// Look 3 deeper: the same three numbers.
        single_thrice: 73 in -500..=1000;
        /// See `single_thrice`.
        single_thrice_line: 320 in 0..=1000;
        /// See `single_thrice`.
        single_thrice_quiet: 218 in 0..=1000;
        /// If other moves are nearly as good, and all are good enough: look this much
        /// less deeply.
        single_not_needed: 3 in 0..=5;
        /// If they are nearly as good where a good reply was expected: this much less.
        single_not_expected: 2 in 0..=5;

        // ---- Looking less deeply at moves ("late move reductions"), in 1024ths of a move ----

        /// How fast the shortening grows with the depth and the number of the move.
        /// Higher: late moves are searched less deeply, and the search as a whole gets
        /// deeper.
        less_growth: 2763 in 0..=8000;
        /// If our position is not improving, this many 512ths more.
        less_not_improving: 206 in 0..=1024;
        /// Every move is shortened by this much, when deciding what to skip...
        less_base: 1133 in -5000..=10_000;
        /// ... and by this much more when it is searched.
        less_search: 691 in -5000..=10_000;
        /// Less for moves that matter at the root: up to this much.
        less_window: 585 in 0..=5000;
        /// Take back this much for every move tried before.
        less_per_move: 65 in 0..=1000;
        /// More where we expect a good reply to end the search.
        less_expected: 3611 in 0..=15_000;
        /// Even more there if the table knows no move.
        less_expected_new: 985 in 0..=15_000;
        /// More if the best known move is a capture.
        less_after_capture: 1054 in 0..=10_000;
        /// More if replies ended the search twice in the positions after this one...
        less_cuts: 251 in 0..=10_000;
        /// ... even more if it was three times or more...
        less_many_cuts: 1124 in 0..=10_000;
        /// ... and more where every move must be refuted.
        less_cuts_all: 1042 in 0..=10_000;
        /// Where every move must be refuted, more in proportion.
        less_all: 273 in 0..=2048;
        /// Less for the best known move.
        less_known_move: 2239 in 0..=10_000;
        /// In positions that were once part of the best line: more when deciding what
        /// to skip...
        less_line_skip: 1013 in 0..=10_000;
        /// ... but less by this much when searching...
        less_line: 2819 in 0..=15_000;
        /// ... and even less if it is the best line now...
        less_line_now: 973 in 0..=15_000;
        /// ... or if the table promises a good score...
        less_line_good: 905 in 0..=15_000;
        /// ... or if it knows the position deeply enough...
        less_line_deep: 935 in 0..=15_000;
        /// ... and where a good reply is expected.
        less_line_deep_expected: 959 in 0..=15_000;
        /// The past of a move counts this many 4096ths. Higher: experience counts more.
        less_history: 428 in 0..=2000;
        /// For captures, the value of the taken piece counts this many 128ths.
        less_victim: 863 in 0..=4000;
        /// A promising move may even be searched this much more deeply.
        less_max_extra: 2 in 0..=3;
        /// At depth 1, or for the first move, there are only steps. More if the table
        /// knows no move here...
        less_first_new: 1057 in 0..=10_000;
        /// ... 1 less deeply from this much shortening on...
        less_step_one: 4628 in 0..=20_000;
        /// ... and 2 less from here on.
        less_step_two: 5772 in 0..=20_000;
        /// If a shortened move turns out better than the best by this many points, look
        /// again 1 deeper than normal.
        again_deeper: 48 in 0..=1000;
        /// If it is better by less than this, 1 less deeply.
        again_shallower: 9 in 0..=1000;

        // ---- The end of the line: captures only ("quiescence search") ----

        /// Skip a capture if even with this many points on top it is not good enough.
        quiet_hope: 328 in 0..=2000;
        /// Look only at this many captures in each position. Checks and taking back do
        /// not count.
        quiet_moves: 2 in 1..=50;
        /// A capture may lose this many points of material.
        quiet_max_loss: 73 in 0..=1000;

        // ---- The window around the previous score ("aspiration window") ----

        /// Expect the average of the previous scores, give or take this many points.
        /// Lower: faster, but more often wrong, and then the depth must be searched
        /// again.
        window: 5 in 1..=1000;
        /// Wider if the scores were large: their average square divided by this. Lower:
        /// wider.
        window_spread: 9000 in 100..=1_000_000;
        /// If it was wrong, make the window wider by one part in so many.
        window_growth: 3 in 1..=20;

        // ---- Which moves to try first ----

        /// How much it counts that a quiet move was good anywhere...
        order_quiet: 2 in 0..=10;
        /// ... and that it was good with the same pawns.
        order_pawns: 2 in 0..=10;
        /// The same for the first moves from the root.
        order_near_root: 8 in 0..=50;
        /// A check that does not lose the piece gets this many points more...
        order_check: 16_384 in 0..=60_000;
        /// ... where losing this many points of material is still accepted.
        order_check_loss: 75 in 0..=1000;
        /// How much the value of a taken piece counts, compared with the past.
        order_victim: 7 in 0..=50;
        /// A capture may lose one part in so many of its order points. Otherwise it is
        /// tried late.
        order_loss: 18 in 1..=200;
        /// Quiet moves with fewer points than this are tried last.
        order_promising: -14_000 in -60_000..=60_000;

        // ---- Learning from the results ----

        /// The best move gains this many points for every move of depth...
        learn_good: 128 in 1..=1000;
        /// ... but at most this many.
        learn_good_max: 1529 in 1..=7000;
        /// The moves tried before it lose this many for every move of depth...
        learn_bad: 882 in 1..=3000;
        /// ... but at most this many.
        learn_bad_max: 2122 in 1..=7000;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_numbers_by_name() {
        assert_eq!("".parse(), Ok(Policy::default()));
        let policy: Policy = "window=25, order_promising=-50".parse().unwrap();
        let expected = Policy { window: 25, order_promising: -50, ..Policy::default() };
        assert_eq!(policy, expected);
        // A mistake must not go unnoticed, or a match would compare nothing.
        for wrong in ["windw=25", "window", "window=", "window=wide", "window=0", "window=9999"] {
            assert!(wrong.parse::<Policy>().is_err(), "{wrong}");
        }
        assert!("windw=25".parse::<Policy>().unwrap_err().contains("window"));
    }

    #[test]
    fn defaults_are_allowed() {
        for &(name, default, low, high) in Policy::ALL {
            assert!(low < high && (low..=high).contains(&default), "{name}");
            assert_eq!(format!("{name}={default}").parse(), Ok(Policy::default()));
        }
    }
}
