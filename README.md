# dojo_engine

A Shogi engine library in Rust, written from scratch by the Shogi Dojo project.
It is meant to play well on a mid-range phone with short thinking times.

| Step | State |
|---|---|
| 1. Rules | done |
| 2. NNUE evaluation (`nn.bin` from [ShogiDojo](https://github.com/hiroshiyui/ShogiDojo)) | next |
| 3. Alpha-beta search and a USI program | planned |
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

## License

GPL-3.0-or-later.
