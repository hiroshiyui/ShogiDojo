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

use super::yaneuraou::Memory;
use crate::types::Move;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// What a stored score means. The search often proves only a limit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    /// The true score is this or higher.
    Lower,
    /// The true score is this or lower.
    Upper,
    /// There is no score: the position was only visited.
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entry {
    pub mv: Move,
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
    /// Was the position ever part of the best line, or close to it? Only the
    /// profile `yaneuraou` uses this.
    pub main_line: bool,
    /// What the network says about the position, or [`NO_EVALUATION`]. Also
    /// only for the profile `yaneuraou`, which saves much work this way.
    pub evaluation: i32,
}

/// Lower than every evaluation.
pub const NO_EVALUATION: i32 = i16::MIN as i32;

/// The first number is `key ^ data`; an unused slot is all 0. A result that is
/// itself all 0 would look unused. That is very rare and does no harm: the search
/// only has to find it again.
#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

/// The age of an entry has only 5 bits, so it starts again after 32 searches.
const AGES: u8 = 32;

/// A position may be stored in any slot of its bucket.
const BUCKET: usize = 4;

pub struct Table {
    slots: Vec<Slot>,
    /// Increases with every search, to recognize old entries.
    age: AtomicU8,
    /// What the threads of the profile `yaneuraou` keep from one move of the
    /// game to the next. They take it out at the start and put it back at the
    /// end, so nobody waits for the lock during a search.
    pub(super) memories: Mutex<Vec<Memory>>,
}

impl Table {
    pub fn new(megabytes: usize) -> Table {
        let count = (megabytes.max(1) << 20) / size_of::<Slot>() / BUCKET * BUCKET;
        Table {
            slots: (0..count).map(|_| Slot::default()).collect(),
            age: AtomicU8::new(0),
            memories: Mutex::default(),
        }
    }

    /// Forget everything (for a new game).
    pub fn clear(&self) {
        for slot in &self.slots {
            slot.check.store(0, Relaxed);
            slot.data.store(0, Relaxed);
        }
        self.memories.lock().expect("no thread panics").clear();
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

    /// Ask the processor to fetch a position that will be needed soon. Fetching
    /// from the main memory takes as long as hundreds of calculations, but the
    /// processor can calculate while it waits.
    pub fn prepare(&self, key: u64) {
        // `black_box` keeps the compiler from removing a read without a use.
        std::hint::black_box(self.bucket(key)[0].data.load(Relaxed));
    }

    pub fn get(&self, key: u64) -> Option<Entry> {
        self.bucket(key).iter().find_map(|slot| {
            let data = slot.data.load(Relaxed);
            (data != 0 && slot.check.load(Relaxed) ^ data == key).then(|| unpack(data))
        })
    }

    pub fn put(&self, key: u64, entry: Entry) {
        let age = self.age.load(Relaxed) % AGES;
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
            let value = unpack(data).depth - 8 * (age.wrapping_sub(age_of(data)) % AGES) as i32;
            if value < worst_value {
                (worst, worst_value) = (slot, value);
            }
        }
        let data = pack(entry, age);
        worst.data.store(data, Relaxed);
        worst.check.store(key ^ data, Relaxed);
    }

    /// Like [`put`](Table::put), but careful with what is known already: a best
    /// move is only replaced by another move, and a much deeper result from the
    /// same search stays.
    pub fn improve(&self, key: u64, entry: Entry) {
        let mut entry = entry;
        let age = self.age.load(Relaxed) % AGES;
        for slot in self.bucket(key) {
            let data = slot.data.load(Relaxed);
            if data == 0 || slot.check.load(Relaxed) ^ data != key {
                continue;
            }
            let known = unpack(data);
            if entry.mv == Move::NONE {
                entry.mv = known.mv;
            }
            if entry.evaluation == NO_EVALUATION {
                entry.evaluation = known.evaluation;
            }
            let reach = entry.depth + 2 * entry.main_line as i32;
            if entry.bound != Bound::Exact && reach <= known.depth - 4 && age_of(data) == age {
                entry = Entry { mv: entry.mv, ..known };
            }
            break;
        }
        self.put(key, entry);
    }

    /// How full the table is with entries of this search, in thousandths.
    pub fn permille_used(&self) -> usize {
        let age = self.age.load(Relaxed) % AGES;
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
        | (entry.evaluation as i16 as u16 as u64) << 32
        | (entry.depth.clamp(0, 255) as u64) << 48
        | (age as u64) << 56
        | (entry.bound as u64) << 61
        | (entry.main_line as u64) << 63
}

fn unpack(data: u64) -> Entry {
    Entry {
        mv: Move::from_bits(data as u16),
        score: (data >> 16) as u16 as i16 as i32,
        evaluation: (data >> 32) as u16 as i16 as i32,
        depth: (data >> 48) as u8 as i32,
        bound: match data >> 61 & 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            2 => Bound::Upper,
            _ => Bound::Unknown,
        },
        main_line: data >> 63 != 0,
    }
}

fn age_of(data: u64) -> u8 {
    (data >> 56) as u8 % AGES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Square;

    fn entry(depth: i32, score: i32) -> Entry {
        let mv = Move::board(Square::new(60), Square::new(59), true);
        Entry { mv, score, depth, bound: Bound::Lower, main_line: false, evaluation: -321 }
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
    fn keeps_what_is_better() {
        let table = Table::new(1);
        let deep = Entry { main_line: true, ..entry(12, 50) };
        table.improve(1, deep);
        assert_eq!(table.get(1), Some(deep));
        // Much shallower: only the move is new.
        let other = Move::board(Square::new(1), Square::new(2), false);
        table.improve(1, Entry { mv: other, ..entry(3, -70) });
        assert_eq!(table.get(1), Some(Entry { mv: other, ..deep }));
        // Without a move or an evaluation, the known ones stay.
        let (mv, evaluation) = (Move::NONE, NO_EVALUATION);
        let nearly = Entry { mv, evaluation, bound: Bound::Upper, ..entry(10, 20) };
        table.improve(1, nearly);
        let expected = Entry { mv: other, evaluation: -321, ..nearly };
        assert_eq!(table.get(1), Some(expected));
        // An exact score is always worth keeping, and so is one from a new search.
        let exact = Entry { bound: Bound::Exact, ..entry(1, 5) };
        table.improve(1, exact);
        assert_eq!(table.get(1), Some(exact));
        table.improve(1, deep);
        table.start_search();
        table.improve(1, entry(2, 9));
        assert_eq!(table.get(1), Some(entry(2, 9)));
        // A visit without a score.
        table.improve(2, Entry { bound: Bound::Unknown, ..entry(0, 0) });
        assert_eq!(table.get(2).unwrap().bound, Bound::Unknown);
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
