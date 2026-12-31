//! The numbers of the profile `simple`, our first search (`search/mod.rs`).
//!
//! Like [`super::policy`] for `dojo`, and explained there: the USI option `Policy`
//! changes them for a match, if the profile is `simple`. A good place to learn what
//! such numbers do, because there are only few.
//!
//! The numbers for depth 1 are used at the end of nearly every line, so they
//! matter most.

use super::policy::numbers;

numbers! {
    /// The numbers of the profile `simple`.
    SimplePolicy {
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
}
