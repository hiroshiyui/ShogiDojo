# dojo_engine

A Shogi engine library in Rust, written from scratch by the Shogi Dojo project.
It is meant to play well on a mid-range phone with short thinking times.

| Step | State |
|---|---|
| 1. Rules | done |
| 2. NNUE evaluation (`nn.bin` from [ShogiDojo](https://github.com/hiroshiyui/ShogiDojo)) | done |
| 3. Alpha-beta search and a USI program | next |
| 4. Stronger search, one tested technique at a time | planned |
| 5. Several CPU cores, tests on the phone | planned |

The library knows nothing about any app or user interface.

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

To run the tests or a program on a phone connected with USB debugging:

```bash
export ANDROID_NDK_HOME=/path/to/ndk
tools/phone.sh test
tools/phone.sh run evaluate nn.bin --speed
```

## License

GPL-3.0-or-later.
