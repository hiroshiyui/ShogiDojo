//! The numbers that shape our own search, all in one place.
//!
//! The search cannot look at everything, so it skips moves that are probably
//! useless and looks less deeply at others. *How* it does this is written in
//! `search/mod.rs`; *how much* is decided by the numbers here. They give the
//! profile `dojo` its character, and nobody can calculate the best ones: they
//! are found by playing matches. The profile `yaneuraou` has its own numbers
//! and ignores these.
//!
//! ## Trying another number
//!
//! No need to build the engine again. The USI option `Policy` changes numbers
//! by name, so one program can play against itself:
//!
//! ```text
//! dojo_match --new dojo_usi --old dojo_usi --option EvalFile=nn.bin \
//!     --new-option Policy=futility_per_move=150,late_moves_base=6
//! ```
//!
//! If the new number wins, write it here as the default, and note the match in
//! `README.md`.
//!
//! ## Units
//!
//! - **Points**: the score of a position. About 100 is a pawn.
//! - **Depth**: how many moves are still to be searched. The numbers of one
//!   depth are used at the end of nearly every line, so they matter most.

/// Defines [`Policy`] from a list of `name: default in lowest..=highest;`.
///
/// Every number is needed in four places: in the struct, in its default, when
/// it is set by name, and in the list of all numbers. This macro writes all
/// four, so a new number needs only one entry below.
macro_rules! policy {
    ($($(#[doc = $text:literal])* $name:ident: $default:literal in $low:literal..=$high:literal;)*) => {
        /// The numbers of our own search. `Policy::default()` is what we play with.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct Policy {
            $($(#[doc = $text])* pub $name: i32,)*
        }

        impl Default for Policy {
            fn default() -> Policy {
                Policy { $($name: $default,)* }
            }
        }

        impl Policy {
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
                        let names: Vec<_> = Policy::ALL.iter().map(|number| number.0).collect();
                        return Err(format!("no number '{name}'; there are {}", names.join(", ")));
                    }
                }
                Ok(())
            }
        }
    };
}

policy! {
    // ---- Skipping quiet moves near the end of a line ----

    /// Quiet moves are skipped only up to this depth. Higher: the search gets
    /// deeper, but overlooks more.
    skip_max_depth: 6 in 0..=20;
    /// "Futility pruning": skip a quiet move if we are behind by more than this
    /// many points...
    futility_base: 100 in 0..=1000;
    /// ... plus this many for every move left to search. Higher: skips less.
    futility_per_move: 180 in 0..=1000;
    /// "Late move pruning": after this many moves...
    late_moves_base: 4 in 1..=100;
    /// ... plus this many times depth x depth, skip all quiet moves that are
    /// left. Higher: skips less.
    late_moves_per_depth: 2 in 0..=20;

    // ---- Stopping early when far ahead ----

    /// "Reverse futility pruning" is used up to this depth.
    ahead_max_depth: 6 in 0..=20;
    /// Stop if we are ahead by this many points for every move left to search.
    /// Lower: stops more often, and is wrong more often.
    ahead_per_move: 100 in 1..=1000;
    /// If our position is improving, count this many moves less there.
    ahead_improving: 1 in 0..=5;
    /// "Null move pruning": let the opponent move twice, from this depth on.
    pass_min_depth: 2 in 1..=20;
    /// After such a pass, search this much less deeply...
    pass_reduction: 3 in 1..=10;
    /// ... and 1 less for every so many moves of depth. Lower: less deeply.
    pass_depth_divisor: 4 in 1..=20;

    // ---- Looking less deeply at late moves ("late move reductions") ----

    /// Only from this depth on.
    late_min_depth: 3 in 2..=20;
    /// So many moves are always searched fully before.
    late_after: 3 in 1..=50;
    /// How much less deeply, in hundredths: this...
    late_base: 50 in 0..=300;
    /// ... plus this times ln(depth) x ln(number of the move). Higher: late
    /// moves are searched less deeply, and the search as a whole gets deeper.
    late_growth: 50 in 0..=200;
    /// If our position is not improving, search late moves this much less.
    late_not_improving: 1 in 0..=5;
    /// A history score of this size changes the depth by 1. The scores go up to
    /// 16,384. Lower: experience from other positions counts more.
    late_history: 3000 in 100..=16_384;
    /// But history never changes it by more than this.
    late_history_max: 2 in 0..=5;

    // ---- Looking deeper when one move is much better ("singular extension") ----

    /// Only from this depth on, because finding out costs time.
    single_min_depth: 6 in 3..=30;
    /// "Much better" means by this many points for every move left to search.
    /// Lower: more moves are extended.
    single_margin: 4 in 0..=50;
    /// The table must know the move from a search at most this much shallower.
    single_known_depth: 3 in 0..=20;

    // ---- The end of the line: captures only ("quiescence search") ----

    /// A capture must gain at least this many points. Below 0: also look at
    /// captures that lose a little.
    capture_min_gain: 0 in -1000..=1000;

    // ---- The window around the previous score ("aspiration window") ----

    /// From this depth on, expect the score of the previous depth...
    window_min_depth: 5 in 2..=20;
    /// ... give or take this many points. Lower: faster, but more often wrong,
    /// and then the depth must be searched again.
    window: 40 in 1..=1000;
    /// If it was wrong, make the window this many times as wide.
    window_growth: 3 in 2..=10;

    // ---- Which moves to try first ----

    /// A quiet move that refuted a position gains this many history points for
    /// every move of depth; the quiet moves tried before it lose as many.
    history_per_depth: 150 in 1..=2000;
    /// Try promotions earlier: a capture that promotes counts as this many
    /// points more...
    promotion_capture: 400 in 0..=2000;
    /// ... and a quiet promotion as this many history points more.
    promotion_quiet: 2000 in 0..=16_384;
}

impl std::str::FromStr for Policy {
    type Err = String;

    /// Reads `name=value,name=value`. Everything not named keeps its default, so
    /// an empty text gives the default policy.
    fn from_str(text: &str) -> Result<Policy, String> {
        let mut policy = Policy::default();
        for part in text.split(',').map(str::trim).filter(|part| !part.is_empty()) {
            let (name, value) =
                part.split_once('=').ok_or_else(|| format!("'{part}' is not name=value"))?;
            let value = value.trim().parse().map_err(|_| format!("'{part}' has no number"))?;
            policy.set(name.trim(), value)?;
        }
        Ok(policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_numbers_by_name() {
        assert_eq!("".parse(), Ok(Policy::default()));
        let policy: Policy = "window=25, capture_min_gain=-50".parse().unwrap();
        let expected = Policy { window: 25, capture_min_gain: -50, ..Policy::default() };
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
