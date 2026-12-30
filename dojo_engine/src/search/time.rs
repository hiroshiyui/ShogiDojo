//! How long to think.

use std::time::Duration;

/// The clock of the player to move, as in the USI command `go`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Clock {
    /// Main time left (持ち時間).
    pub remaining: Duration,
    /// Time added after each move (フィッシャー).
    pub increment: Duration,
    /// Time per move once the main time is used up (秒読み).
    pub byoyomi: Duration,
}

/// Do not start another round of the search after `soft`; stop at `hard`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Budget {
    pub soft: Duration,
    pub hard: Duration,
}

impl Budget {
    /// Use exactly this long.
    pub fn fixed(time: Duration) -> Budget {
        Budget { soft: time, hard: time }
    }

    /// Divide the time over the game. `margin` is kept back for delays
    /// outside the engine.
    pub fn from_clock(clock: Clock, margin: Duration) -> Budget {
        // Everything that could be used for this move without losing on time.
        let available = (clock.remaining + clock.byoyomi + clock.increment).saturating_sub(margin);
        if clock.remaining < clock.byoyomi {
            // Only (or almost only) byoyomi is left, and it cannot be saved up.
            let time = available.max(Duration::from_millis(1));
            return Budget::fixed(time);
        }
        // A game takes perhaps 40 more moves of our own.
        let least = Duration::from_millis(1);
        let share = clock.remaining / 40 + clock.increment * 4 / 5 + clock.byoyomi;
        let share = share.max(least);
        let limit = available.max(least);
        Budget {
            soft: share.min(limit),
            hard: (share * 3).min(limit * 3 / 4).max(share.min(limit)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(value: u64) -> Duration {
        Duration::from_millis(value)
    }

    #[test]
    fn never_uses_more_than_there_is() {
        for remaining in [0, 5, 100, 1000, 60_000, 3_600_000] {
            for increment in [0, 1000, 5000] {
                for byoyomi in [0, 1000, 10_000] {
                    let clock = Clock {
                        remaining: ms(remaining),
                        increment: ms(increment),
                        byoyomi: ms(byoyomi),
                    };
                    let budget = Budget::from_clock(clock, ms(100));
                    let total = remaining + increment + byoyomi;
                    assert!(budget.soft <= budget.hard, "{clock:?} {budget:?}");
                    assert!(budget.hard <= ms(total.saturating_sub(100).max(1)), "{clock:?}");
                    assert!(budget.soft >= ms(1).min(budget.hard));
                }
            }
        }
    }

    #[test]
    fn byoyomi_is_used_fully() {
        let clock = Clock { byoyomi: ms(5000), ..Clock::default() };
        assert_eq!(Budget::from_clock(clock, ms(100)), Budget::fixed(ms(4900)));
    }
}
