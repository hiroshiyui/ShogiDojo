# dojo_engine

A Shogi engine library in Rust, written from scratch as a part of Shogi Dojo.
It is meant to play well on a mid-range phone with short thinking times.

| Step | State |
|---|---|
| 1. Rules | done |
| 2. NNUE evaluation (`nn.bin` from [`train_nnue.py`](../doc/nnue/NNUE_Training.md)) | done |
| 3. Alpha-beta search and a USI program | done |
| 4. Stronger search: three profiles, see below | done: `yaneuraou` beat ぴよ将棋 Lv40 10–0; `dojo` started from it and gets our own numbers |
| 5. Several CPU cores, tests on the phone | done |

The library knows nothing about any app or user interface.

- **To use it in an app,** read [Deployment.md](../doc/nnue/Deployment.md). The
  shortest working program is `examples/choose_move.rs`.
- **How much memory it needs, and why,** is explained in
  [Memory_Usage.md](../doc/nnue/Memory_Usage.md).

## Rules

`src/lib.rs` says in which order to read the code. Covered:

- all legal moves, including 二歩, 行き所のない駒 and 打ち歩詰め
- 千日手 (fourfold repetition), and the loss for 連続王手の千日手 (perpetual check)
- 入玉宣言勝ち by the 27-point rule (27点法)
- positions as SFEN and moves in USI notation, with strict checks

```rust
use dojo_engine::{Position, legal_moves};

let mut position = Position::start();
let mv = position.parse_move("7g7f").unwrap();
position.play(mv);
assert_eq!(legal_moves(&position).len(), 30);
position.undo();
```

## Evaluation

`src/nnue/mod.rs` explains the parts. It loads networks trained by ShogiDojo
(`train_nnue.py`), and others of the same shape such as Suisho5's:

```rust
use dojo_engine::nnue::{Evaluator, Network};

let network = Network::from_bytes(&std::fs::read("nn.bin")?)?;
let mut evaluator = Evaluator::new(&network);
let score = evaluator.evaluate(&position); // for the side to move
evaluator.play(&position, mv); // always before position.play(mv)
position.play(mv);
```

Speed on one core, including move generation (`evaluate nn.bin --speed`,
2026-12-30, K-P network):

| | Plain Rust | Best instructions |
|---|---|---|
| Nokia G50 (Snapdragon 480) | 0.17 million/s | 0.29 million/s (`sdot`) |
| PC, while also training a network | 0.18 million/s | 0.88 million/s (AVX2) |

## Search

`src/search/mod.rs` explains the method: alpha-beta with iterative deepening, a
quiescence search for captures, a table of known positions, and move ordering.
To see further, it also skips what is probably useless. Each such technique
stays only if it wins a match against the version without it.

There are three profiles to choose from, with the USI option `Profile`. They share
the rules, the network, the table and the threads.

| Profile | What it is |
|---|---|
| `yaneuraou` | An imitation of the search of [YaneuraOu](https://github.com/yaneurao/YaneuraOu) (やねうら王), in `src/search/yaneuraou/`. It takes over all techniques at once, because they depend on each other. See [NOTICE.md](../NOTICE.md) for its origin. Its numbers stay as they are. |
| `dojo` (default) | The same search with **our own numbers**, in `src/search/policy.rs`, and with some randomness: it should play like a human, not like a machine. It started on 2027-01-01 with the numbers of `yaneuraou`, and becomes our own with every number that we change. |
| `simple` | Our first search, in `src/search/mod.rs`. Much weaker, but the easiest to read: start here. |

**Names in older results:** until 2027-01-01, `simple` was called `dojo`. We have
corrected this file; the documents in `doc/nnue/` say so where it matters.

First results (2026-12-31, `nnue_kp256.nnue`, one core of a PC):

| `yaneuraou` against | Per move | Games | Score |
|---|---|---|---|
| `simple` | 0.2 seconds | 10 | 90% |
| `simple`, a second match | 0.2 seconds | 42 | 98% |
| the real YaneuraOu, same network | 100,000 positions | 200 | 45.0%, Elo -35 (-82 to +11) |

The last row compares equal numbers of *positions*: the imitation is
then close to the original, but probably a little weaker. The real YaneuraOu also
searches more positions per second, so with equal *time* the gap must be larger;
we have not measured that yet.

Speed with one thread on the same eight positions (PC, 2026-12-31, middle of
five runs, which differed by about 10% up and down):

| Program | Positions per second |
|---|---|
| `yaneuraou`, first version | 0.87 million |
| `yaneuraou`, faster version | 0.99 million |
| the real YaneuraOu | 1.36 million |

The faster version finds exactly the same moves and scores. The table of known
positions now also keeps the network's score, and is asked for the next position
before it is needed; pinned pieces, checks and attackers are worked out less
often.

To let the profiles play each other, start the same program twice:

```bash
cargo run --release --bin dojo_match -- \
    --new target/release/dojo_usi --new-option Profile=yaneuraou \
    --old target/release/dojo_usi --old-option Profile=simple \
    --option EvalFile=../nnue_kp256.nnue --go "movetime 200" --games 10
```

Ten games only show a very large difference. Leave out `--games` for a reliable
answer.

The profiles `yaneuraou` and `dojo` need 91 MB of memory more for each thread. On the
two fast cores of a Nokia G50 it searches about 660,000 positions per second (first
version: 630,000; `simple`: 846,000), and looked 26 moves ahead in 14.5 seconds in two
test positions (2026-12-31).

### The techniques of the profile `simple`

Results so far, at 60 ms per move with a K-P network (2026-12-30):

| Technique | Games | Score | Elo (95% interval) |
|---|---|---|---|
| Null move pruning | 322 | 56.5% | +46 (+9 to +83) |
| Late move reductions | 122 | 63.1% | +93 (+35 to +157) |
| Reverse futility pruning | 82 | 67.1% | +124 (+51 to +208) |
| Skipping captures that lose material | 608 | 54.8% | +33 (+7 to +60) |
| Futility and late move pruning, aspiration windows, and the table in the quiescence search, together | 136 | 63.2% | +94 (+37 to +157) |
| No extra depth for checks | 726 | 54.7% | +33 (+7 to +59) |
| History decides the reduction | 622 | 55.9% | +41 (+14 to +69) |
| Singular extensions with multi-cut | 148 | 60.8% | +76 (+28 to +128) |
| Noticing whether the position is improving | 120 | 66.7% | +120 (+54 to +196) |
| Futility pruning only when further behind (180 instead of 120 per move) | 662 | 54.8% | +34 (+9 to +59) |

**Several cores:** with 4 cores, it beat itself with 1 core by 76.0% in 50 games,
Elo +200 (+106 to +334), at 100 ms per move on a PC (2026-12-31). The number of
positions per second was 2.8 times as high.

Tried and left out:

| Technique | Games | Score | Elo (95% interval) |
|---|---|---|---|
| Ignoring captures that cannot help enough (without exceptions) | 90 | 39.4% | -74 (-151 to -4) |
| The same, with exceptions for checks and taking back | 170 | 43.5% | -45 (-95 to +3) |
| Less depth without a move from the table | 1000 | 51.5% | +10 (-11 to +32) |
| Skipping all moves that lose material at shallow depth | 86 | 34.3% | -113 (-192 to -44) |
| Mate in one before the quiescence search | 144 | 41.3% | -61 (-116 to -9) |
| Continuation history (the better of two settings) | 800 | 52.0% | +14 (-9 to +37) |
| Singular extensions with twice the margin, without multi-cut | 800 | 53.2% | +23 (-1 to +46) |
| Checks at the start of the quiescence search, alone | 234 | 58.5% | +60 (+18 to +104) |
| The same, on top of "improving" | 318 | 46.7% | -23 (-60 to +14) |
| Skipping moves with a bad history at shallow depth | 796 | 51.4% | +10 (-12 to +32) |
| Reducing late moves half a step less | 800 | 48.8% | -9 (-32 to +14) |
| Reducing captures too | 164 | 43.0% | -49 (-100 to -0) |
| Generating moves in stages | 1200 | 52.2% | +16 (-4 to +35) |

On 2027-01-01 we tried to add ideas of `yaneuraou` one by one, at 100 ms per move.
We stopped when `dojo` took over that search as a whole, so most matches are
undecided:

| Technique | Games | Score | Elo (95% interval) |
|---|---|---|---|
| Shortening from the second move on | 228 | 41.9% | -57 (-106 to -10) |
| The same, also captures and checks, and 2 more where a good reply is expected | 366 | 46.7% | -23 (-57 to +11) |
| Shortening 2 more where a good reply is expected | 420 | 53.6% | +25 (-7 to +57) |
| Correcting the network | 400 | 49.1% | -6 (-39 to +26) |
| Skipping by the shortened depth | 400 | 47.9% | -15 (-48 to +18) |
| Same board, fewer pieces in hand: nearly lost | 180 | 53.6% | +25 (-25 to +76) |
| Looking deeper after a surprise | 40 | 51.2% | +9 (-103 to +122) |

None helped clearly alone, although all of them are part of the much stronger
search. This fits what we read in its code: they depend on each other.

What to try next, and why:
[Search_Techniques.md](../doc/nnue/Search_Techniques.md).

To test a change, keep the program from before it and let both play:

```bash
cargo run --release --bin dojo_match -- \
    --new target/release/dojo_usi --old /path/to/older/dojo_usi \
    --option EvalFile=/path/to/nn.bin --jobs 4
```

To try another *number*, you need no second program. The numbers of the profile
`dojo` are in [`src/search/policy.rs`](src/search/policy.rs), each with its
meaning and range, and the option `Policy` changes them by name (those of `simple`
are in `src/search/simple_policy.rs`):

```bash
cargo run --release --bin dojo_match -- \
    --new target/release/dojo_usi --old target/release/dojo_usi \
    --option TemperaturePercent=0 \
    --new-option Policy=futility_per_move=100,late_moves_base=4 \
    --option EvalFile=/path/to/nn.bin --jobs 4
```

`TemperaturePercent=0` switches off the randomness of `dojo`, so that the better
number wins and not the better luck. If the new number wins, make it the default in
`policy.rs`. A mistyped name stops
the match with an error.

The openings are 1,000 balanced positions from Floodgate games
(`tools/openings.txt`, written by `tools/make_openings.py`). The match ends when
the result is clear.

To play against it in an app such as ShogiHome, register this program as a USI
engine and set its option `EvalFile` to our trained network, `nnue_kp256.nnue` in
the folder above this one, or to another `nn.bin`:

```bash
cargo build --release --bin dojo_usi      # target/release/dojo_usi
```

| Option | Default | Meaning |
|---|---|---|
| `EvalFile` | `nn.bin` | The network |
| `Profile` | `dojo` | The search: `dojo`, `yaneuraou` or `simple` |
| `Policy` | (empty) | Other numbers for the profile `dojo` or `simple`, such as `window=8,late_moves_base=4` |
| `TemperaturePercent` | -1 | 0 plays the best move; above 0, also worse moves; -1 is up to the profile, see below |
| `Threads` | 1 | CPU cores to use |
| `USI_Hash` | 64 | Size of the table of known positions, in MB |
| `FV_SCALE` | 16 | Divides the scores: 16 for our networks, 24 for Suisho5's |
| `NetworkDelay` | 100 | Milliseconds of each move kept back for delays |

**Playing like a human.** An engine that always plays the best move plays the same
game again and again. `dojo` has some randomness of its own: its temperature is 0.2
pawns, so a move that is 0.2 pawns worse than the best is played about a third as
often. In 20 tries from the start position it opened with three or four different moves,
`yaneuraou` always with the same one. Before it plays another move than the best, it
takes a second, deeper look, so that it varies its play without silly mistakes.
[`src/search/temperature.rs`](src/search/temperature.rs) explains how.

- To make `dojo` looser or stricter, change `temperature` in `src/search/policy.rs`.
- `TemperaturePercent` sets it for any profile: 0 always plays the best move, and 60
  means 0.6 pawns. The default, -1, leaves it to the profile.

The price is strength. Against `yaneuraou`, with 50,000 positions per move
(2027-01-01):

| | Games | Score |
|---|---|---|
| Same numbers, no randomness, but a quarter fewer positions | 120 | 32% |
| `dojo` with a temperature of 0.01: practically always the best move | 222 | 35% |
| **`dojo` as it is, temperature 0.2** | 122 | 25% |
| The same without the second look | 42 | 17% |

So a good part of the price is only the quarter of the search that `dojo` spends on
the other moves. The rows are not all from the same version of the program, but we
saw no difference between those versions.

On one core of the Nokia G50 it searches 400,000 to 500,000 positions per second.
In two test positions it looked 17 and 21 moves ahead within 7 seconds
(2026-12-30). With `Threads` 2 it is twice as fast: 846,000 instead of 410,000
positions per second in one position (2026-12-31). **Do not use more threads than
the phone has fast cores**, which is two on the G50: the slow ones add little, and
Android needs them.

## Testing

```bash
cargo test
cargo clippy --all-targets
cargo run --release --bin perft -- 5     # counts 19,861,490 move sequences
```

The move generator is compared with two independent programs:

- **python-shogi**: the same legal moves in 3,000 random positions
  (`tests/legal_moves.txt`, written by `tools/make_legal_moves.py`)
- **YaneuraOu** v9.40: the same number of 3-move sequences in 300 of those
  positions, 99,396,896 in total (checked by hand on 2026-12-30)

The evaluation gave exactly YaneuraOu's score in all 3,000 positions, for a K-P
network and for Suisho5's HalfKP network (checked by hand on 2026-12-30).

The search is compared with a simple version that skips nothing: without the
selective techniques, the scores must be equal. And whenever it claims a mate, the tests play it out.

To run the tests or a program on a phone connected with USB debugging:

```bash
export ANDROID_NDK_HOME=/path/to/ndk
tools/phone.sh test
tools/phone.sh run evaluate nn.bin --speed
```

Programs started this way use only the fastest cores of the phone.

## License

GPL-3.0-or-later.
