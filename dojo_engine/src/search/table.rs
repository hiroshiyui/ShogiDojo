//! The table of known positions ("transposition table", 置換表).
//!
//! Different move orders often lead to the same position. The search stores
//! what it found out about each position, so it need not do the work again. The
//! stored best move is also an excellent first guess when the position is
//! searched more deeply later.
//!
//! The table has a fixed size, so new entries must replace old ones. Several
//! threads may use it at once without locks: an entry is two numbers, and the
//! first is `key ^ second`. If two threads write at the same time and mix up an
//! entry, the key no longer fits and the entry is ignored.

use crate::types::Move;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// What a stored score means. The search often proves only a limit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    /// The true score is this or higher.
    Lower,
    /// The true score is this or lower.
    Upper,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entry {
    pub mv: Move,
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
}

/// The first number is `key ^ data`; an unused slot is all 0.
#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

/// A position may be stored in any slot of its bucket.
const BUCKET: usize = 4;

pub struct Table {
    slots: Vec<Slot>,
    /// Increases with every search, to recognize old entries.
    age: AtomicU8,
}

impl Table {
    pub fn new(megabytes: usize) -> Table {
        let count = (megabytes.max(1) << 20) / size_of::<Slot>() / BUCKET * BUCKET;
        Table { slots: (0..count).map(|_| Slot::default()).collect(), age: AtomicU8::new(0) }
    }

    /// Forget everything (for a new game).
    pub fn clear(&self) {
        for slot in &self.slots {
            slot.check.store(0, Relaxed);
            slot.data.store(0, Relaxed);
        }
    }

    pub fn start_search(&self) {
        self.age.fetch_add(1, Relaxed);
    }

    fn bucket(&self, key: u64) -> &[Slot] {
        // Maps the key evenly onto the buckets, without a slow division.
        let buckets = (self.slots.len() / BUCKET) as u128;
        let index = ((key as u128 * buckets) >> 64) as usize;
        &self.slots[index * BUCKET..][..BUCKET]
    }

    pub fn get(&self, key: u64) -> Option<Entry> {
        self.bucket(key).iter().find_map(|slot| {
            let data = slot.data.load(Relaxed);
            (data != 0 && slot.check.load(Relaxed) ^ data == key).then(|| unpack(data))
        })
    }

    pub fn put(&self, key: u64, entry: Entry) {
        let age = self.age.load(Relaxed);
        let mut worst = &self.bucket(key)[0];
        let mut worst_value = i32::MAX;
        for slot in self.bucket(key) {
            let data = slot.data.load(Relaxed);
            let known = data != 0 && slot.check.load(Relaxed) ^ data == key;
            if known || data == 0 {
                worst = slot;
                break;
            }
            // Deep results are worth keeping, results of old searches are not.
            let value = unpack(data).depth - 8 * age.wrapping_sub(age_of(data)) as i32;
            if value < worst_value {
                (worst, worst_value) = (slot, value);
            }
        }
        let data = pack(entry, age);
        worst.data.store(data, Relaxed);
        worst.check.store(key ^ data, Relaxed);
    }

    /// How full the table is with entries of this search, in thousandths.
    pub fn permille_used(&self) -> usize {
        let age = self.age.load(Relaxed);
        let sample = &self.slots[..self.slots.len().min(1000)];
        let used = sample.iter().filter(|slot| {
            let data = slot.data.load(Relaxed);
            data != 0 && age_of(data) == age
        });
        used.count() * 1000 / sample.len()
    }
}

// Layout: move (16 bits), score (16), depth (8), age (8), bound (2), and one
// bit that is always set, so that a used slot is never 0.

fn pack(entry: Entry, age: u8) -> u64 {
    entry.mv.bits() as u64
        | (entry.score as i16 as u16 as u64) << 16
        | (entry.depth.clamp(0, 255) as u64) << 32
        | (age as u64) << 40
        | (entry.bound as u64) << 48
        | 1 << 63
}

fn unpack(data: u64) -> Entry {
    Entry {
        mv: Move::from_bits(data as u16),
        score: (data >> 16) as u16 as i16 as i32,
        depth: (data >> 32) as u8 as i32,
        bound: match data >> 48 & 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            _ => Bound::Upper,
        },
    }
}

fn age_of(data: u64) -> u8 {
    (data >> 40) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Square;

    fn entry(depth: i32, score: i32) -> Entry {
        let mv = Move::board(Square::new(60), Square::new(59), true);
        Entry { mv, score, depth, bound: Bound::Lower }
    }

    #[test]
    fn gives_back_what_was_stored() {
        let table = Table::new(1);
        for (key, score) in [(1, -29_990), (u64::MAX, 31_000), (1 << 63, 0)] {
            assert_eq!(table.get(key), None);
            table.put(key, entry(7, score));
            assert_eq!(table.get(key), Some(entry(7, score)));
        }
        table.clear();
        assert_eq!(table.get(1), None);
    }

    #[test]
    fn replaces_the_least_useful_entry() {
        let table = Table::new(1);
        // Small keys all belong to the first bucket.
        for (key, depth) in [(1, 9), (2, 3), (3, 8), (4, 7), (5, 5)] {
            table.put(key, entry(depth, 0));
        }
        assert_eq!(table.get(2), None, "the shallowest entry goes");
        assert!([1, 3, 4, 5].iter().all(|&key| table.get(key).is_some()));
        table.start_search();
        table.put(6, entry(1, 0));
        table.put(7, entry(1, 0));
        assert!(table.get(6).is_some() && table.get(7).is_some(), "old entries go first");
        assert!(table.get(1).is_some());
    }
}
